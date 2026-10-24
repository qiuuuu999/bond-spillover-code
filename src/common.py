"""Shared paths, loading, the yield filter, and plot style used by all step scripts."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PARQUET = ROOT / "data/processed/bond_returns.parquet"
PORT_DIR = ROOT / "data/processed/portfolios"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"

RET_COLS = ["ret_exc_lead", "ret_texc_lead"]
RATINGS = ["IG+", "IG-", "SG"]

# Plot colors (reference palette from the dataviz skill, categorical slots 1-3)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def load():
    return pd.read_parquet(PARQUET)


def yield_flags(df):
    """Boolean flags for each yield rule. A row can trip more than one.

    Rule A (missing): yield is NaN -> cannot be sorted at all.
    Rule B (non-positive): yield <= 0. A USD corporate bond yield should never
        be zero or negative; this also catches the absurd values (-146,963 etc.).
    Rule C (above 100%): yield > 1.0. Mostly real distressed junk bonds close
        to maturity. NOT applied in the main sample, only as a robustness flag.
    """
    y = df["yield"]
    return pd.DataFrame(
        {
            "A_missing": y.isna(),
            "B_nonpositive": y <= 0,
            "C_above_100pct": y > 1.0,
        },
        index=df.index,
    )


def clean_sample(df):
    """Main sample: drop rule A and rule B rows. Rule C rows are kept."""
    f = yield_flags(df)
    return df[~(f["A_missing"] | f["B_nonpositive"])].copy()


def style_axes(ax, title=None, ylabel=None):
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    if title:
        ax.set_title(title, loc="left", fontsize=11, color=INK)
    if ylabel:
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9)


def save_fig(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGS / name, dpi=130)
    plt.close(fig)
    return f"figures/{name}"


def md_table(df, floatfmt="{:.4f}"):
    """Small markdown table writer (avoids needing the tabulate package)."""
    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return str(v)
        if isinstance(v, (int, np.integer)):
            return f"{v:,}"
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else floatfmt.format(v)
        return str(v)

    cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for idx, row in df.astype(object).iterrows():
        lines.append("| " + " | ".join([str(idx)] + [fmt(v) for v in row]) + " |")
    return "\n".join(lines)
