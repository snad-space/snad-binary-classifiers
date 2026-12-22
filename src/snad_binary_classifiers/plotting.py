def plot_config():
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "mathtext.fontset": "dejavuserif",
            "font.size": 22,
            "axes.linewidth": 1.2,
            "lines.linewidth": 2.2,
            "grid.linestyle": "--",
            "grid.alpha": 0.5,
        }
    )
    for axis in ("xtick", "ytick"):
        plt.rc(
            axis,
            direction="in",
            **{"major.size": 8, "major.width": 2, "minor.size": 5, "minor.width": 1.5},
        )
