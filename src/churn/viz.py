"""Small matplotlib figures used by the Streamlit app (kept out of the UI for testability)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from . import config, theme  # noqa: E402

BAND_COLORS = theme.BAND_COLORS

# App figures sit on the lavender page background, so they share it instead of drawing white boxes.
plt.rcParams.update({
    "figure.facecolor": theme.BG, "axes.facecolor": theme.BG, "savefig.facecolor": theme.BG,
    "text.color": theme.TEXT, "axes.labelcolor": theme.TEXT, "xtick.color": theme.MUTED,
    "ytick.color": theme.MUTED, "axes.edgecolor": theme.GRID,
})


def risk_gauge(probability: float):
    """Horizontal gauge showing the probability against the Low/Medium/High bands."""
    fig, ax = plt.subplots(figsize=(7, 1.6))
    for low, high, label in config.RISK_BANDS:
        ax.barh(0, min(high, 1.0) - low, left=low, color=BAND_COLORS[label], alpha=0.85, height=0.5)
        ax.text((low + min(high, 1.0)) / 2, 0.42, label, ha="center", fontsize=9, color=theme.TEXT)
    ax.axvline(probability, color=theme.TEXT, lw=3)
    ax.text(probability, -0.45, f"{probability:.0%}", ha="center", va="top", fontsize=12,
            fontweight="bold")
    ax.set(xlim=(0, 1), ylim=(-0.8, 0.7))
    ax.axis("off")
    fig.tight_layout()
    return fig


def local_effects_chart(effects: pd.DataFrame, top: int = 8):
    """Diverging bars: red raises churn probability, green lowers it."""
    df = effects.head(top).iloc[::-1]
    labels = [f"{f} = {v}" if not isinstance(v, float) else f"{f} = {v:.1f}"
              for f, v in zip(df["feature"], df["value"])]
    colors = [theme.HIGH if e > 0 else theme.LOW for e in df["effect"]]
    fig, ax = plt.subplots(figsize=(7, 0.5 * len(df) + 1.2))
    ax.barh(labels, df["effect"] * 100, color=colors)
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="Change in churn probability vs. an average customer (percentage points)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def churn_rate_bar(table: pd.DataFrame, column: str, overall: float):
    """Bar chart of churn rate per category (``table`` from ``eda.churn_rate_by``)."""
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.barh(table[column].astype(str), table["churn_rate"], color=theme.PRIMARY)
    ax.axvline(overall, color="black", ls="--", lw=1)
    for y, r in enumerate(table["churn_rate"]):
        ax.text(r + 0.005, y, f"{r:.0%}", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set(xlabel="Churn rate", title=f"Churn rate by {column}")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
