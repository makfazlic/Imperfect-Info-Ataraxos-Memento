"""Train PPO or magnetic PPO with fresh full-duel self-play rollouts."""
import argparse
import json
import random
import shutil
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from ..magnets import add_magnet_arguments, magnet_options

from .agent import AtaraxosAgent
from .buffer import RolloutBuffer
from .config import TrainConfig
from .encoder import build_card_vocab
from .model import ActorCritic
from .ppo import PPOTrainer


def serialized_config(config, algorithm):
    """Keep the PPO schema intact; MMD records its effective optimizer settings."""
    data = asdict(config)
    if algorithm == 'mmd':
        data['algorithm'] = algorithm
        data['magnet'] = config.ppo.magnet
    return data


def check_disk_space(directory: Path, minimum_gib: float):
    free = shutil.disk_usage(directory).free / 1024**3
    if free < minimum_gib:
        raise RuntimeError(f"Training stopped: {free:.2f} GiB free on {directory}, "
                           f"minimum {minimum_gib:g} GiB")


def save_checkpoint(path, model, trainer, vocab, config, update, attempts, *, algorithm='ppo'):
    """Save a completed update atomically; preserve the exact vocabulary."""
    check_disk_space(path.parent, config.min_free_disk_gb)
    tmp = path.with_suffix('.tmp')
    torch.save({
        'algorithm': algorithm,
        'update': update,
        'attempts': attempts,
        'config': serialized_config(config, algorithm),
        'vocab': vocab,
        'model_state_dict': model.state_dict(),
        **({'magnet_state': trainer.magnet.state_dict()} if algorithm == 'mmd' else {}),
        'optimizer_state_dict': trainer.optimizer.state_dict(),
        'shuffle_rng_state': trainer.generator.get_state(),
        'torch_rng_state': torch.get_rng_state(),
    }, tmp)
    tmp.replace(path)



# Presentation only: no access to model tensors, gradients, or RNG.
class TrainingDashboard:
    """Rich live view in a terminal; plain text when redirected or Rich is absent."""

    def __init__(self, config, deck, parameters, output, *, algorithm="ppo"):
        self.algorithm = algorithm
        self.algorithm_label = algorithm.upper()
        self.config = config
        self.deck = deck.name
        self.parameters = parameters
        self.output = output
        self.started = time.perf_counter()
        self.state = dict(update=0, completed=0, phase="Preparing",
                          phase_start=self.started, accepted=0, attempts=0,
                          batch_accepted=0, batch_attempts=0, decisions=0,
                          illegal=0, wins=(0, 0), draws=0, transitions=0,
                          policy=0, steps=0, recent=(), history=(),
                          rejects={}, checkpoint="initial.pt", seed=None,
                          last_update_end=self.started, update_started=self.started,
                          update_seconds=0.0)
        self.console = self.live = None
        try:
            from rich.console import Console
            from rich.live import Live
        except ImportError:
            return
        self.console = Console()
        if self.console.is_terminal and not self.console.is_dumb_terminal:
            self.live = Live(console=self.console, get_renderable=self.render,
                             refresh_per_second=2, transient=False,
                             redirect_stdout=True, redirect_stderr=True)

    def __enter__(self):
        if self.live:
            self.live.start(refresh=True)
        else:
            print(f"{self.algorithm_label} | device={self.config.device} | deck={self.deck} | "
                  f"parameters={self.parameters:,} | seed={self.config.seed} | "
                  f"target={self.config.updates * self.config.duels_per_update:,} games",
                  flush=True)
        return self

    def __exit__(self, exc_type, exc, tb):
        self._set(phase=("Complete" if exc_type is None else
                         "Interrupted" if issubclass(exc_type, KeyboardInterrupt)
                         else "Failed"))
        if self.live:
            self.live.stop()
        return False  # never suppress a training exception

    def _set(self, **changes):
        # Publish a new snapshot; the Rich refresh thread only reads snapshots.
        self.state = {**self.state, **changes}
        if self.live and self.live.is_started:
            self.live.refresh()

    def begin_update(self, update):
        now = time.perf_counter()
        self._set(update=update, phase="Collecting rollout", phase_start=now,
                  update_started=now, batch_accepted=0, batch_attempts=0, batch_rejects={}, seed=None)

    def begin_duel(self, seed):
        self._set(seed=seed, phase="Playing duel", phase_start=time.perf_counter())

    def duel_finished(self, result, accepted, rejected_duels):
        s = self.state
        wins = list(s["wins"])
        draws = s["draws"]
        if accepted:
            if result.winner is None:
                draws += 1
            else:
                wins[result.winner] += 1
        outcome = ("Draw" if result.winner is None else f"Seat {result.winner}") if accepted else "Rejected"
        rejected = dict(s["rejects"])
        # buffer.rejected_duels is per-update, so add only the new rejection.
        if not accepted:
            prior = s.get("batch_rejects", {})
            for reason, count in rejected_duels.items():
                delta = count - prior.get(reason, 0)
                if delta > 0:
                    rejected[reason] = rejected.get(reason, 0) + delta
        event = (s["attempts"] + 1, s["seed"], result.decisions,
                 outcome, str(result.termination), bool(accepted))
        self._set(phase="Collecting rollout", phase_start=time.perf_counter(),
                  attempts=s["attempts"] + 1,
                  accepted=s["accepted"] + int(accepted),
                  batch_attempts=s["batch_attempts"] + 1,
                  batch_accepted=s["batch_accepted"] + int(accepted),
                  decisions=s["decisions"] + result.decisions,
                  illegal=s["illegal"] + sum(result.illegal_actions),
                  wins=tuple(wins), draws=draws, rejects=rejected,
                  batch_rejects=dict(rejected_duels),
                  recent=(s["recent"] + (event,))[-4:])
        if not self.live:
            print(f"Update {s['update']}/{self.config.updates} | "
                  f"duel {self.state['batch_attempts']} | seed={s['seed']} | "
                  f"{result.termination} | decisions={result.decisions:,} | "
                  f"accepted={accepted} | {outcome}", flush=True)

    def optimize(self):
        self._set(phase=f"Optimizing {self.algorithm_label}", phase_start=time.perf_counter())

    def checkpoint(self, name):
        self._set(checkpoint=name)

    def update_finished(self, row):
        s = self.state
        now = time.perf_counter()
        self._set(completed=row["update"], phase="Update complete",
                  phase_start=now, last_update_end=now,
                  update_seconds=now - s["update_started"],
                  transitions=row["total_transitions"],
                  policy=row["total_policy_decisions"],
                  steps=s["steps"] + row["optimizer_steps"],
                  history=(s["history"] + (dict(row),))[-20:],
                  seed=None)
        if not self.live:
            magnetic = (f"\n  Magnet KL={row['magnet_kl']:.6g} | "
                        f"Behavior KL (during update)={row['behavior_kl_during_update']:.6g} | "
                        f"alpha={row['magnet_coef']:g} beta={row['behavior_kl_coef']:g}"
                        if self.algorithm == 'mmd' else "")
            print(f"  {self.algorithm_label}: policy={row['policy_loss']:+.5f} "
                  f"value={row['value_loss']:.5f} KL={row['kl_new_old']:.6g} "
                  f"entropy={row['entropy']:.4f} clip={row['clip_fraction']:.1%} "
                  f"grad={row['grad_norm']:.4f} loss={row['loss']:+.5f}\n"
                  f"  Games {s['accepted']}/{self.config.updates * self.config.duels_per_update} | "
                  f"rejected={s['attempts'] - s['accepted']} | "
                  f"illegal={s['illegal']} | seats={s['wins']} draws={s['draws']} | "
                  f"transitions={row['total_transitions']:,} | "
                  f"optimizer steps={self.state['steps']:,} | "
                  f"rollout={row['rollout_seconds']:.1f}s "
                  f"optimize={row['optimization_seconds']:.1f}s | "
                  f"checkpoint={s['checkpoint']}{magnetic}", flush=True)

    @staticmethod
    def _clock(seconds):
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    @staticmethod
    def _spark(values):
        if not values:
            return "—"
        chars = "▁▂▃▄▅▆▇█"
        lo, hi = min(values), max(values)
        if hi == lo:
            return chars[3] * len(values)
        return "".join(chars[min(7, int(7 * (v - lo) / (hi - lo)))] for v in values)

    def render(self):
        from rich import box
        from rich.console import Group
        from rich.panel import Panel
        from rich.progress_bar import ProgressBar
        from rich.table import Table
        from rich.text import Text

        s, cfg = self.state, self.config
        now = time.perf_counter()
        completed = s["completed"]
        finished = s["phase"] in ("Complete", "Interrupted", "Failed")
        elapsed = (s["last_update_end"] if s["phase"] == "Complete" else now) - self.started
        if completed:
            mean = (s["last_update_end"] - self.started) / completed
            remaining = max(0, mean * (cfg.updates - completed)
                            - max(0, now - s["last_update_end"]))
            eta = self._clock(remaining)
        else:
            eta = "calculating…"
        if s["phase"] == "Complete":
            eta = "00:00:00"
        elif finished:
            eta = "—"
        phase = s["phase"]
        if s["seed"] is not None and phase == "Playing duel":
            phase += f" · seed {s['seed']}"
        if not finished:
            phase += f" · {self._clock(now - s['phase_start'])}"
        target = cfg.updates * cfg.duels_per_update
        rejected = s["attempts"] - s["accepted"]

        header = Text(f"{cfg.device.upper()} · {self.parameters:,} parameters · "
                      f"{self.deck} · seed {cfg.seed}", style="dim")
        progress = Table.grid(padding=(0, 1), expand=True)
        progress.add_column(width=14)
        progress.add_column(ratio=1)
        progress.add_column(justify="right", no_wrap=True)
        progress.add_row("Updates", ProgressBar(total=cfg.updates, completed=completed,
                         complete_style="cyan", finished_style="green"),
                         f"{completed}/{cfg.updates} ({completed/cfg.updates:.0%})")
        progress.add_row("Usable games", ProgressBar(total=target, completed=s["accepted"],
                         complete_style="cyan", finished_style="green"),
                         f"{s['accepted']:,}/{target:,}")
        progress.add_row("Current batch", ProgressBar(total=cfg.duels_per_update,
                         completed=s["batch_accepted"], complete_style="blue",
                         finished_style="green"),
                         f"{s['batch_accepted']}/{cfg.duels_per_update}")
        phase_line = Text(f"{phase}  |  update {s['update']}/{cfg.updates}",
                          style="bold cyan" if not finished else
                          "bold green" if phase == "Complete" else "bold red")
        timing = Text(f"Elapsed {self._clock(elapsed)}  ·  ETA {eta}  ·  "
                      f"Last update {s['update_seconds']:.1f}s", style="dim")

        # All outcomes count accepted games only. This is self-play, not evaluation.
        accepted = s["accepted"]
        seat = " / ".join(f"{n:,} ({n/accepted:.0%})" if accepted else "0 (—)"
                          for n in (*s["wins"], s["draws"]))
        latest = s["history"][-1] if s["history"] else None
        stats = Table.grid(padding=(0, 1), expand=True)
        stats.add_column(style="dim", ratio=1)
        stats.add_column(ratio=2)
        stats.add_column(style="dim", ratio=1)
        stats.add_column(ratio=2)
        stats.add_row("Attempts", f"{s['attempts']:,}", "Rejected / illegal",
                      Text(f"{rejected:,} / {s['illegal']:,}", style="yellow" if rejected or s["illegal"] else "green"))
        stats.add_row("Engine decisions", f"{s['decisions']:,}", "Trained decisions", f"{s['transitions']:,}")
        ratio = f"{s['policy']/s['transitions']:.1%}" if s["transitions"] else "—"
        stats.add_row("Policy decisions", f"{s['policy']:,} ({ratio})", "Optimizer steps", f"{s['steps']:,}")
        stats.add_row("Seat 0 / 1 / draw", seat, "Acceptance",
                      f"{accepted/s['attempts']:.1%}" if s["attempts"] else "—")

        table = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False,
                      show_edge=False, padding=(0, 1))
        table.add_column(f"{self.algorithm_label} metric", style="dim", ratio=2)
        table.add_column("Latest", justify="right", ratio=1)
        table.add_column("Mean (last 10)", justify="right", ratio=1)
        table.add_column("Recent trend", ratio=2)
        metrics = (
            ("Policy loss", "policy_loss", "+.5f"),
            ("Value loss", "value_loss", ".5f"),
            ("Total loss", "loss", "+.5f"),
            ("KL (new || old, final)", "kl_new_old", ".3g"),
            ("Entropy (nats)", "entropy", ".4f"),
            ("Clip fraction", "clip_fraction", ".1%"),
            ("Grad norm (pre-clip)", "grad_norm", ".4f"),
        )
        if self.algorithm == 'mmd':
            metrics += (
                ("Magnet KL (during update)", "magnet_kl", ".4g"),
                ("Behavior KL (during update)", "behavior_kl_during_update", ".4g"),
            )
        for label, key, fmt in metrics:
            series = [r[key] for r in s["history"] if key in r]
            tail = series[-10:]
            table.add_row(label, format(series[-1], fmt) if series else "—",
                          format(sum(tail) / len(tail), fmt) if tail else "—",
                          Text(self._spark(series), style="cyan"))

        throughput = "Rollout —  ·  Optimize —  ·  Collection —"
        if latest:
            speed = latest["attempted_decisions"] / max(latest["rollout_seconds"], 1e-9)
            throughput = (f"Rollout {latest['rollout_seconds']:.1f}s  ·  "
                          f"Optimize {latest['optimization_seconds']:.1f}s  ·  "
                          f"Collection {speed:,.0f} decisions/s")
        rejects = ", ".join(f"{k}: {v}" for k, v in sorted(s["rejects"].items()))
        footer = Text(f"Checkpoint: {s['checkpoint']}  ·  Logs: {self.output}/metrics.jsonl",
                      style="dim")
        settings = Text(f"LR {cfg.ppo.learning_rate:g}  ·  epochs {cfg.ppo.epochs}  ·  "
                        f"batch {cfg.ppo.minibatch_size}  ·  γ {cfg.gamma:g}  ·  "
                        f"GAE λ {cfg.gae_lambda:g}  ·  TD λ {cfg.td_lambda:g}", style="dim")
        magnetic_settings = None
        if self.algorithm == 'mmd':
            magnetic_settings = Text(
                f"{cfg.ppo.magnet} magnet · α {cfg.ppo.magnet_coef:g} · β {cfg.ppo.behavior_kl_coef:g} · entropy bonus off",
                style="dim")
        min_height = 30 if self.algorithm == 'mmd' else 25
        if self.console.height < min_height or self.console.width < 78:
            compact = [
                header, phase_line, progress, timing,
                Text(f"Attempts {s['attempts']:,} · rejected {rejected:,} · illegal {s['illegal']:,}"),
                Text(f"Decisions {s['decisions']:,} · trained {s['transitions']:,} · "
                     f"policy {s['policy']:,} · steps {s['steps']:,}"),
                Text(f"Seat wins / draws: {seat}", style="dim"),
            ]
            if latest:
                compact.extend([
                    Text(f"Policy {latest['policy_loss']:+.5f} · Value {latest['value_loss']:.5f} · "
                         f"Loss {latest['loss']:+.5f}"),
                    Text(f"KL {latest['kl_new_old']:.3g} · Entropy {latest['entropy']:.4f} · "
                         f"Clip {latest['clip_fraction']:.1%} · Grad {latest['grad_norm']:.4f}"),
                    Text(throughput),
                ])
            if magnetic_settings is not None:
                compact.append(magnetic_settings)
                if latest:
                    compact.append(Text(f"Magnet KL {latest['magnet_kl']:.4g} · "
                                        f"Behavior KL (during update) {latest['behavior_kl_during_update']:.4g}"))
            if rejects:
                compact.append(Text(f"Rejections: {rejects}", style="yellow"))
            compact.append(footer)
            return Panel(Group(*compact), title=f"[bold cyan] ATARAXOS / {self.algorithm_label} [/]",
                         border_style="cyan")
        parts = [header, phase_line, progress, timing, stats, table, Text(throughput)]
        # Keep the main statistics visible on short terminals.
        if magnetic_settings is not None:
            parts.append(magnetic_settings)
        if self.console.height >= (40 if self.algorithm == 'mmd' else 37):
            games = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False, padding=(0, 1))
            for label in ("Recent duel", "Seed", "Decisions", "Outcome", "Termination"):
                games.add_column(label)
            for num, seed, decisions, outcome, termination, ok in s["recent"]:
                games.add_row(str(num), str(seed), f"{decisions:,}",
                              Text(outcome, style="green" if ok else "yellow"), termination)
            if s["recent"]:
                parts.append(games)
            parts.append(settings)
            parts.append(Text("Seat outcomes measure self-play bias, not playing strength. "
                              "Trends are scaled per metric.", style="dim"))
        if rejects:
            parts.append(Text(f"Rejections: {rejects}", style="yellow"))
        parts.append(footer)
        return Panel(Group(*parts), title=f"[bold cyan] ATARAXOS / {self.algorithm_label} SELF-PLAY [/]",
                     border_style="cyan" if not finished else
                     "green" if s["phase"] == "Complete" else "yellow")



def restore_run(output, model, trainer, vocab, config, algorithm):
    log = output / 'metrics.jsonl'
    lines = log.read_bytes().splitlines(keepends=True) if log.exists() else []
    folder = output / 'checkpoints'
    paths = sorted(folder.glob('update_*.pt'), reverse=True)
    for path in [*paths, folder / 'initial.pt']:
        step = 0 if path.stem == 'initial' else int(path.stem.split('_')[1])
        if step > len(lines):
            continue
        if step:
            try:
                last = json.loads(lines[step - 1])
            except json.JSONDecodeError:
                continue
            if last['update'] != step:
                raise ValueError(f'Unexpected metrics sequence at {path}')
        break
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    previous = checkpoint['config'].copy()
    current = serialized_config(config, algorithm)
    for key in ('output_dir', 'min_free_disk_gb', 'max_attempts_per_update', 'updates'):
        previous.pop(key)
        current.pop(key)
    if (previous != current or checkpoint['algorithm'] != algorithm
            or checkpoint['vocab'] != vocab or checkpoint['update'] != step
            or (step and checkpoint['attempts'] != last['total_attempts'])):
        raise ValueError(f'Incompatible checkpoint or metrics: {path}')
    if step >= config.updates:
        print(f"Already reached update {config.updates} at {path}", flush=True)
        return step, checkpoint['attempts'], last
    model.load_state_dict(checkpoint['model_state_dict'])
    trainer.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    trainer.generator.set_state(checkpoint['shuffle_rng_state'])
    torch.set_rng_state(checkpoint['torch_rng_state'])
    if algorithm == 'mmd':
        state = checkpoint['magnet_state']
        if state['name'] != config.ppo.magnet or state['steps'] != step:
            raise ValueError('Inconsistent magnet checkpoint')
        trainer.magnet.steps = step
        if trainer.magnet.reference is not None:
            trainer.magnet.reference.load_state_dict(state['reference'])
    if len(lines) > step:
        shutil.copy2(log, output / f'metrics_before_resume_{time.time_ns()}.jsonl')
        tmp = log.with_suffix('.tmp')
        tmp.write_bytes(b''.join(lines[:step]))
        tmp.replace(log)
    print(f'Resuming {path}', flush=True)
    return step, checkpoint['attempts'], last if step else {}


def train(config: TrainConfig, *, algorithm='ppo', magnet_coef=None, behavior_kl_coef=None, magnet_settings=None,
          resume=False):
    from ygobench.engine.full_duel import run_duel

    if algorithm == 'mmd':
        from .mmd import MMDConfig, MMDTrainer
        # Match PPO's entropy coefficient by default, without double-counting entropy.
        alpha = config.ppo.entropy_coef if magnet_coef is None else magnet_coef
        beta = MMDConfig().behavior_kl_coef if behavior_kl_coef is None else behavior_kl_coef
        settings = asdict(config.ppo)
        settings.update(entropy_coef=0.0, magnet_coef=alpha, behavior_kl_coef=beta)
        config = replace(config, ppo=MMDConfig(**settings, **(magnet_settings or {})))
        trainer_class = MMDTrainer
    elif algorithm == 'ppo':
        if magnet_coef is not None or behavior_kl_coef is not None:
            raise ValueError('Magnetic coefficients require --algorithm mmd')
        trainer_class = PPOTrainer
    else:
        raise ValueError(f'Unknown algorithm: {algorithm}')

    deck = Path(config.deck)
    if not deck.is_file():
        raise FileNotFoundError(f'Deck not found: {deck}. Run from YGO-Bench root.')
    if config.device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS is unavailable; use --device cpu.')
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.torch_threads)
    vocab = build_card_vocab()
    model = ActorCritic(len(vocab) + 3).to(config.device)
    trainer = trainer_class(model, config.ppo, seed=config.seed)
    buffer = RolloutBuffer(gamma=config.gamma, gae_lambda=config.gae_lambda,
                           td_lambda=config.td_lambda)

    output = Path(config.output_dir)
    if resume and config.save_replays:
        raise ValueError('Resume requires replay saving to be disabled')
    output.mkdir(parents=True, exist_ok=resume)
    check_disk_space(output, config.min_free_disk_gb)
    if resume and (output / 'checkpoints/initial.pt').exists():
        completed, attempts, last = restore_run(output, model, trainer, vocab, config, algorithm)
    else:
        (output / 'checkpoints').mkdir()
        if config.save_replays:
            (output / 'duels').mkdir()
        completed, attempts, last = 0, 0, {}
        save_checkpoint(output / 'checkpoints/initial.pt', model, trainer, vocab,
                        config, 0, attempts, algorithm=algorithm)
    if completed >= config.updates:
        return output
    (output / 'config.json').write_text(json.dumps(serialized_config(config, algorithm), indent=2) + '\n')
    total_transitions = last.get('total_transitions', 0)
    total_policy = last.get('total_policy_decisions', 0)
    total_accepted = last.get('total_accepted_duels', 0)
    with TrainingDashboard(config, deck, sum(p.numel() for p in model.parameters()), output,
                           algorithm=algorithm) as dashboard:
        dashboard.state.update(attempts=attempts, accepted=total_accepted, completed=completed)
        for update in range(completed + 1, config.updates + 1):
            buffer.clear()
            model.eval()
            start = time.perf_counter()
            wins = [0, 0]
            draws = 0
            attempted_decisions = 0
            illegal_actions = 0
            attempt_count = 0
            dashboard.begin_update(update)

            # No optimizer steps until the entire rollout is collected.
            while (buffer.accepted_duels < config.duels_per_update
                   and attempt_count < config.max_attempts_per_update):
                check_disk_space(output, config.min_free_disk_gb)
                seed = config.seed + attempts
                # Keep training engine seeds separate from the reserved evaluation range.
                if config.eval_seed <= seed < config.eval_seed + config.eval_duels:
                    raise RuntimeError('Training seed overlaps reserved evaluation seeds.')
                agents = [AtaraxosAgent(seed=2 * seed + seat, model=model,
                                        vocab=vocab, record_raw=False)
                          for seat in (0, 1)]
                attempts += 1
                attempt_count += 1
                dashboard.begin_duel(seed)
                result = run_duel(deck, deck, agent1=agents[0], agent2=agents[1],
                                  seed=seed, max_decisions=config.max_decisions,
                                  save_replay=config.save_replays,
                                  output_dir=output / 'duels' / f'{attempts:06d}')
                attempted_decisions += result.decisions
                illegal_actions += sum(result.illegal_actions)
                accepted = buffer.add_duel(result, agents[0].trajectory, agents[1].trajectory)
                for agent in agents:
                    agent.trajectory.clear()  # buffer owns the accepted tensor references
                if accepted:
                    if result.winner is None:
                        draws += 1
                    else:
                        wins[result.winner] += 1
                dashboard.duel_finished(result, accepted, buffer.rejected_duels)

            if buffer.accepted_duels != config.duels_per_update or not buffer.policy_count:
                raise RuntimeError(f'Insufficient usable rollout: {buffer.accepted_duels} '
                                   f'accepted, {buffer.policy_count} policy decisions, '
                                   f'rejected={dict(buffer.rejected_duels)}. '
                                   'No optimization performed for this update.')

            rollout_seconds = time.perf_counter() - start
            dashboard.optimize()
            start = time.perf_counter()
            metrics = trainer.update(buffer)
            optimization_seconds = time.perf_counter() - start
            total_transitions += len(buffer)
            total_policy += buffer.policy_count
            total_accepted += buffer.accepted_duels
            row = {
                'update': update, 'attempts': attempt_count, 'total_attempts': attempts,
                'accepted_duels': buffer.accepted_duels, 'total_accepted_duels': total_accepted,
                'rejected_duels': dict(buffer.rejected_duels), 'wins_by_seat': wins,
                'draws': draws, 'attempted_decisions': attempted_decisions,
                'illegal_actions': illegal_actions, 'total_transitions': total_transitions,
                'total_policy_decisions': total_policy, 'rollout_seconds': rollout_seconds,
                'optimization_seconds': optimization_seconds, **metrics,
            }
            if algorithm == 'mmd':
                row['algorithm'] = algorithm
            # Checkpoint before recording completion at scheduled boundaries.
            if update % config.checkpoint_every == 0 or update == config.updates:
                save_checkpoint(output / 'checkpoints' / f'update_{update:04d}.pt',
                                model, trainer, vocab, config, update, attempts, algorithm=algorithm)
                dashboard.checkpoint(f'update_{update:04d}.pt')
            check_disk_space(output, config.min_free_disk_gb)
            with (output / 'metrics.jsonl').open('a') as file:
                file.write(json.dumps(row, allow_nan=False) + '\n')
            dashboard.update_finished(row)
            buffer.clear()

    print(f'Training complete: {output}', flush=True)
    return output


def main():
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--algorithm', choices=('ppo', 'mmd'), default='ppo')
    parser.add_argument('--magnet-coef', type=float, help='MMD alpha (default: PPO entropy coefficient)')
    parser.add_argument('--behavior-kl-coef', type=float, help='MMD beta (default: 0.1)')
    parser.add_argument('--updates', type=int, default=defaults.updates)
    parser.add_argument('--duels-per-update', type=int, default=defaults.duels_per_update)
    parser.add_argument('--max-attempts-per-update', type=int)
    parser.add_argument('--max-decisions', type=int, default=defaults.max_decisions)
    parser.add_argument('--save-replays', action=argparse.BooleanOptionalAction, default=defaults.save_replays)
    parser.add_argument('--min-free-disk-gb', type=float, default=defaults.min_free_disk_gb)
    parser.add_argument('--checkpoint-every', type=int, default=defaults.checkpoint_every)
    parser.add_argument('--epochs', type=int, default=defaults.ppo.epochs)
    parser.add_argument('--seed', type=int, default=defaults.seed)
    parser.add_argument('--deck', default=defaults.deck)
    parser.add_argument('--device', choices=('cpu', 'mps'), default=defaults.device)
    parser.add_argument('--output-dir', help='Default: runs/ppo_baseline or runs/mmd_baseline')
    parser.add_argument('--resume', action='store_true')
    add_magnet_arguments(parser)
    args = parser.parse_args()
    if args.algorithm == 'ppo' and (args.magnet_coef is not None or args.behavior_kl_coef is not None or magnet_options(args)):
        parser.error('Magnetic coefficients require --algorithm mmd')
    output_dir = (args.output_dir if args.output_dir is not None else
                  defaults.output_dir if args.algorithm == 'ppo' else 'runs/mmd_baseline')
    attempt_limit = (args.max_attempts_per_update if args.max_attempts_per_update is not None
                     else max(defaults.max_attempts_per_update, args.duels_per_update * 4))
    config = replace(defaults, updates=args.updates, duels_per_update=args.duels_per_update,
                     max_attempts_per_update=attempt_limit, max_decisions=args.max_decisions,
                     checkpoint_every=args.checkpoint_every, seed=args.seed, deck=args.deck,
                     save_replays=args.save_replays, min_free_disk_gb=args.min_free_disk_gb,
                     device=args.device, output_dir=output_dir,
                     ppo=replace(defaults.ppo, epochs=args.epochs))
    train(config, algorithm=args.algorithm, magnet_coef=args.magnet_coef,
          behavior_kl_coef=args.behavior_kl_coef, magnet_settings=magnet_options(args),
          resume=args.resume)


if __name__ == '__main__':
    main()
