import webbrowser

from . import bulk_plot, bulk_run, bulk_run_strength as sweep


def dashboard():
    sources = {
        key: (root, options)
        for root, variants in ((bulk_run.OUTPUT, bulk_run.EXPERIMENTS),
                               (sweep.OUTPUT, sweep.EXPERIMENTS))
        for key, (_, options) in variants.items()
    }
    return bulk_plot.dashboard(output=sweep.OUTPUT, games_list=sweep.GAMES,
                               sources=sources, strengths=sweep.STRENGTHS)


if __name__ == "__main__":
    webbrowser.open(dashboard().resolve().as_uri())
