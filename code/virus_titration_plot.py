"""Virus titration plot: % tNGFR+ cells per virus dilution (SANDER sheet).

Usage: python virus_titration_plot.py path/to/RESULTS_SANDER-NATALI.xlsx
Writes virus_titration_transduction.pdf next to this script.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import openpyxl
import pandas as pd
from matplotlib.lines import Line2D

xlsx = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("RESULTS_SANDER-NATALI.xlsx")
out = Path(__file__).with_name("virus_titration_transduction.pdf")

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.direction": "out", "ytick.direction": "out",
    "legend.frameon": False, "pdf.fonttype": 42,
    "savefig.dpi": 400, "savefig.bbox": "tight",
})

raw = pd.read_excel(xlsx, sheet_name="SANDER", header=None)
tab = raw.iloc[34:40, 0:5].copy()
tab.columns = ["dilution", "JURKAT-PRAME", "JURKAT_NY_ESO", "TPR_PRAME", "TPR-NY_ESO"]
tab = tab.astype(float)
wells = raw.iloc[1:25, 1].astype(float).values.reshape(6, 4)
assert np.allclose(wells, tab.iloc[:, 1:].values), "summary table differs from well values"

series = [
    ("JURKAT-PRAME",  "PRAME scFv, Jurkat",    "#B2182B", "-",  "o"),
    ("TPR_PRAME",     "PRAME scFv, TPR",       "#B2182B", "--", "s"),
    ("JURKAT_NY_ESO", "NY-ESO-1 scFv, Jurkat", "#2166AC", "-",  "o"),
    ("TPR-NY_ESO",    "NY-ESO-1 scFv, TPR",    "#2166AC", "--", "s"),
]

# kept wells = rows of the well list (A2:B25) filled green (theme accent6) in the sheet, minus NOT_CHOSEN below
ws = openpyxl.load_workbook(xlsx)["SANDER"]
kept = []
for r in range(2, 26):
    fl = ws.cell(r, 2).fill
    if fl.fill_type == "solid" and fl.fgColor.type == "theme" and fl.fgColor.theme == 9:
        i = r - 2
        kept.append((tab["dilution"].iloc[i // 4], tab.columns[1 + i % 4]))
# Of the NY-ESO-1 scFv in TPR cells, only the 1:50 well is marked as chosen; its 1:250 well is green in the sheet too.
NOT_CHOSEN = {(250.0, "TPR-NY_ESO")}
assert NOT_CHOSEN <= {(float(d), c) for d, c in kept}
kept = [(d, c) for d, c in kept if (float(d), c) not in NOT_CHOSEN]

RING = dict(ls="none", marker="o", mfc="none", mec="#222222", mew=1.0, alpha=0.8)
fig, ax = plt.subplots(figsize=(4.6, 3.1))
for dil, col in kept:  # rings first, semi-transparent, so the data points sit on top
    ax.plot(dil, tab.loc[tab["dilution"] == dil, col].iloc[0], ms=12, zorder=2, **RING)
for col, lab, c, ls, m in series:
    ax.plot(tab["dilution"], tab[col], ls=ls, marker=m, color=c, lw=1.4, ms=5,
            mfc=c if ls == "-" else "white", mec=c, mew=1.2, label=lab, zorder=3)
ax.set_xscale("log")
ax.set_xticks(tab["dilution"])
ax.set_xticklabels(["1:50", "1:250", "1:1250", "1:6250", "1:31k", "1:156k"])
ax.minorticks_off()
ax.set_xlabel("Virus dilution")
ax.set_ylabel("Transduced cells (% tNGFR$^+$)")
ax.set_ylim(0, 55)
ax.margins(x=0.05)
h, l = ax.get_legend_handles_labels()
h.append(Line2D([], [], ms=10, **RING))
l.append("Kept for further use")
ax.legend(h, l, loc="upper right", handlelength=2.6)
fig.savefig(out)
print("saved", out)
