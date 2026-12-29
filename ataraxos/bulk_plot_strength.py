import webbrowser

from . import bulk_plot, bulk_run, bulk_run_strength as sweep


def dashboard():
    sources = {game: {} for game in bulk_run.GAMES}
    for experiment in (bulk_run, sweep):
        for game in experiment.GAMES:
            for key, (_, options) in experiment.EXPERIMENTS.items():
                sources[game][key] = (experiment.OUTPUT, options)
    return bulk_plot.dashboard(output=sweep.OUTPUT, sources=sources, strengths=sweep.STRENGTHS)


if __name__ == "__main__":
    webbrowser.open(dashboard().resolve().as_uri())
