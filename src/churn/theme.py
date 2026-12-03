"""Single source of truth for colours, shared by the Streamlit app and every figure.

Keep in sync with ``.streamlit/config.toml`` (Streamlit reads its own copy of the base colours).
"""

from __future__ import annotations

from matplotlib.colors import LinearSegmentedColormap

PRIMARY = "#7357F6"  # violet: churn / main accent
GLOW = "#0E8FB0"     # teal: customers who stay / secondary accent
BG = "#F7F5FF"
CARD = "#FFFFFF"
TEXT = "#20193A"
MUTED = "#6B6585"
GRID = "#E4E0F4"

LOW = "#16A37F"
MID = "#E59A0B"
HIGH = "#E0457B"

BAND_COLORS = {"Low": LOW, "Medium": MID, "High": HIGH}
MODEL_PALETTE = [PRIMARY, GLOW, LOW, MID, HIGH]

# Soft white-to-violet ramp for matrices.
SEQUENTIAL = LinearSegmentedColormap.from_list("churn_seq", ["#FFFFFF", "#D9D1FF", PRIMARY])
