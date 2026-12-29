from unittest.mock import patch

import pytest
import torch

pytest.importorskip("pyspiel")

from ataraxos import bulk_run
from ataraxos.leduc_poker.buffer import RolloutBuffer
from ataraxos.leduc_poker.environment import GAME, game_table, rollout
from ataraxos.leduc_poker.mmd import MMDConfig, MMDTrainer
from ataraxos.leduc_poker.model import ActorCritic
from ataraxos.leduc_poker.ppo import PPOConfig, PPOTrainer
from ataraxos.magnets import PolicyAverage


def test_jobs():
    bulk_run.check_files()
    with patch.object(bulk_run, "train_game") as train:
        bulk_run.run_jobs()
    jobs = {call.args for call in train.call_args_list}
    assert len(jobs) == train.call_count == 294
    assert {game for game, _, _ in jobs} == set(bulk_run.GAMES)


@pytest.mark.parametrize("name", ["arithmetic", "geometric"])
def test_policy_average(name):
    model = ActorCritic(GAME)
    _, info, legal = game_table()
    magnet = PolicyAverage(model, name, 0.75, info, legal)
    old = magnet.log_probs.exp()
    with torch.no_grad():
        model.actor.bias[0] += 3
        new = model.batch(info, legal)[0].softmax(-1)
    magnet.update(model)
    expected = .75 * old + .25 * new if name == "arithmetic" else old ** .75 * new ** .25
    torch.testing.assert_close(magnet.log_probs.exp(), expected / expected.sum(1, keepdim=True))
    assert not magnet.log_probs.requires_grad
    assert not magnet.log_probs.exp()[legal < 0].any()


def test_no_magnet_keeps_behavior_kl():
    model = ActorCritic(GAME)
    trainer = MMDTrainer(model, MMDConfig(magnet="none", magnet_coef=0))
    buffer = RolloutBuffer()
    rollout(model, buffer, 42, 0, 16)
    metrics = trainer.update(buffer)
    assert metrics["magnet_kl"] == 0
    assert metrics["behavior_kl_coef"] == .1
    assert metrics["behavior_kl_during_update"] > 0


def test_uniform_matches_entropy_without_behavior_penalty():
    from copy import deepcopy
    model = ActorCritic(GAME)
    ppo = PPOTrainer(model, PPOConfig(epochs=1))
    mmd = MMDTrainer(deepcopy(model), MMDConfig(epochs=1, behavior_kl_coef=0))
    buffer = RolloutBuffer()
    rollout(model, buffer, 42, 0, 16)
    ppo.update(buffer)
    mmd.update(buffer)
    torch.testing.assert_close(model.state_dict(), mmd.model.state_dict())


def test_strength_sweep(tmp_path, monkeypatch):
    from ataraxos import bulk_run_strength as sweep

    monkeypatch.setattr(sweep, "OUTPUT", tmp_path)
    with patch.object(bulk_run, "train_game") as train:
        sweep.main()
    actual = set()
    for call in train.call_args_list:
        game, variant, seed = call.args
        assert call.kwargs["root"] == tmp_path
        assert variant not in bulk_run.EXPERIMENTS
        algorithm, opts = call.kwargs["variants"][variant]
        assert algorithm == "mmd" and opts["behavior-kl-coef"] == 0.1
        actual.add((game, seed, opts["magnet"], opts["magnet-coef"]))
    assert actual == {(game, seed, magnet, alpha)
                      for game in ("goofspiel", "leduc_poker") for seed in bulk_run.SEEDS
                      for magnet in bulk_run.MAGNETS for alpha in (0.001, 0.1, 0.2)}
    assert len(actual) == train.call_count == 252
