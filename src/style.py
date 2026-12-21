"""Matplotlib style copied from the notebook (preamble.py + cell 0)."""

import matplotlib.pyplot as plt
from cycler import cycler

XGFS_NORMAL6 = [
    (64 / 255, 83 / 255, 211 / 255),
    (221 / 255, 179 / 255, 16 / 255),
    (181 / 255, 29 / 255, 20 / 255),
    (0 / 255, 190 / 255, 255 / 255),
    (251 / 255, 73 / 255, 176 / 255),
    (0 / 255, 178 / 255, 93 / 255),
    (202 / 255, 202 / 255, 202 / 255),
]


def apply():
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 14,
            "axes.labelsize": 16,
            "axes.titlesize": 18,
            "xtick.labelsize": 14,
            "ytick.labelsize": 14,
            "legend.fontsize": 14,
            "lines.linewidth": 1.8,
            "lines.markersize": 5.5,
            "axes.linewidth": 1.2,
            "xtick.major.size": 6,
            "xtick.major.width": 1.2,
            "xtick.minor.size": 4,
            "xtick.minor.width": 1.0,
            "ytick.major.size": 6,
            "ytick.major.width": 1.2,
            "ytick.minor.size": 4,
            "ytick.minor.width": 1.0,
            "figure.dpi": 300,
            "figure.constrained_layout.use": True,
            "axes.prop_cycle": cycler(color=XGFS_NORMAL6),
            "legend.frameon": True,
            "legend.framealpha": 0.9,
            "legend.fancybox": True,
            "legend.edgecolor": "0.6",
            "legend.facecolor": "white",
            "legend.borderpad": 0.6,
            "legend.labelspacing": 0.4,
            "legend.handlelength": 1.8,
        }
    )
