"""Global configuration for the EDA visualization package."""

from __future__ import annotations

from pathlib import Path

import matplotlib

# Headless-safe backend: figures are saved to disk, not shown interactively.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent
FIGURES_DIR = PROJECT_ROOT / "figures"
EDA_RESULTS_FILE = PROJECT_ROOT / "eda_results.txt"

# Adjust these to your local dataset locations (used by run_eda.main()).
DATA_ROOTS: dict[str, str] = {
    "denso": "data/denso",
    "zhang2020": "data/zhang2020",
    "niri2023": "data/niri2023",
    "buchicchio2023": "data/buchicchio2023",
    "stanford": "data/stanford",
    "kit228": "data/kit228",
}

# --------------------------------------------------------------------------- #
# Font / style
# --------------------------------------------------------------------------- #
FONT_FAMILY = "Times New Roman"
TITLE_SIZE = 15
AXIS_LABEL_SIZE = 13
TICK_SIZE = 11
LEGEND_SIZE = 11
ANNOTATION_SIZE = 11

FIGURE_SINGLE = (8, 6)
DPI = 300

EOL_COLOR = "#D62728"       # red
KNEE_COLOR = "#2CA02C"      # green
KNEE_ALT_COLOR = "#9467BD"  # purple
WARBURG_COLOR = "#7F7F7F"   # grey for 45-degree reference line

# Colorblind-friendly categorical palette (ColorBrewer / seaborn colorblind).
CB_PALETTE = [
    "#0173B2", "#DE8F05", "#029E73", "#D55E00",
    "#CC78BC", "#CA9161", "#FBAFE4", "#949494",
    "#ECE133", "#56B4E9",
]

GRID_COLOR = "#D9D9D9"


def setup_style() -> None:
    """Apply the global matplotlib style (font, sizes, grid, palette)."""
    plt.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "axes.titlesize": TITLE_SIZE,
            "axes.titleweight": "bold",
            "axes.labelsize": AXIS_LABEL_SIZE,
            "xtick.labelsize": TICK_SIZE,
            "ytick.labelsize": TICK_SIZE,
            "legend.fontsize": LEGEND_SIZE,
            "figure.dpi": DPI,
            "savefig.dpi": DPI,
            "axes.grid": True,
            "grid.color": GRID_COLOR,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": AXIS_LABEL_SIZE,
        }
    )


def dataset_fig_dir(dataset_name: str) -> Path:
    """Return (and create) the figure directory for one dataset."""
    d = FIGURES_DIR / dataset_name
    d.mkdir(parents=True, exist_ok=True)
    return d


def summary_fig_dir() -> Path:
    """Return (and create) the summary figure directory."""
    d = FIGURES_DIR / "summary"
    d.mkdir(parents=True, exist_ok=True)
    return d
