"""Why a pool with 9.8 % edited alleles contains almost no knockout cells.

Usage: python allele_knockout_odds.py [output.png]
Needs numpy and matplotlib. Writes allele_knockout_odds.png next to this script unless an output path is given.

(a) 200 model cells with two alleles each; 39 of the 400 alleles (9.8 %, the best pool: FM3, GP100_Benchling,
    round 2) are edited at random. 84 % of the edits shift the frame: the measured share in that same trace
    (TIDE spectrum -1 4.7 %, -2 2.3 %, -3 1.5 %, +1 1.3 %; 8.3 of 9.8 % are frameshifts), so 33 of the 39 edited
    alleles carry a frameshift and 6 an in-frame indel. A cell loses the protein only when both alleles carry a
    frameshift. The draw shown (seed 10) has 1 such cell; 1.4 are expected.
(b) % of cells with no working copy = (edited fraction x 0.84)^n for n = 2 or 3 copies, alleles edited
    independently; dotted: upper limit if all edits sit in the same cells, edited fraction x 0.84^2.
    The marked points are the editing levels of the three best pools (1.1, 5.5 and 9.8 %), all drawn with
    the frameshift share of the 9.8 % trace.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle, Patch
from matplotlib.ticker import FixedLocator, NullLocator

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("allele_knockout_odds.png")
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "xtick.direction": "out",
                     "ytick.direction": "out", "savefig.dpi": 400, "savefig.bbox": "tight"})

F_EDIT, FS, SEED = 0.098, 0.84, 10
NCOL, NROW = 20, 10
N = NCOL * NROW
n_edit = round(2 * N * F_EDIT)
n_fs = round(n_edit * FS)
rng = np.random.default_rng(SEED)
state = np.zeros(2 * N, int)               # 0 unedited, 1 in-frame indel, 2 frameshift
idx = rng.choice(2 * N, n_edit, replace=False)
state[idx[:n_fs]] = 2
state[idx[n_fs:]] = 1
state = state.reshape(N, 2)
null = (state == 2).all(axis=1)
expected = N * (F_EDIT * FS) ** 2

COLS = {0: "#E3E3E3", 1: "#9A9A9A", 2: "#1F1F1F"}
NULL_FILL = "#F4C38B"

fig = plt.figure(figsize=(7.2, 3.45))
gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1], wspace=0.28, left=0.03, right=0.98, top=0.82, bottom=0.24)
ax = fig.add_subplot(gs[0])
for k in range(N):
    c, r = k % NCOL, NROW - 1 - k // NCOL
    ax.add_patch(FancyBboxPatch((c + 0.06, r + 0.06), 0.88, 0.88, boxstyle="round,pad=0,rounding_size=0.18",
                                fc=NULL_FILL if null[k] else "white", ec="#1F1F1F" if null[k] else "#B0B0B0",
                                lw=1.3 if null[k] else 0.5))
    for a in range(2):
        ax.add_patch(Rectangle((c + 0.24 + a * 0.30, r + 0.22), 0.22, 0.56, fc=COLS[state[k, a]], ec="none"))
ax.set_xlim(0, NCOL)
ax.set_ylim(0, NROW)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title(f"200 cells, 9.8 % of alleles edited: {null.sum()} cell\n"
             f"without a working copy ({expected:.1f} expected)", loc="left")

bx = fig.add_subplot(gs[1])
f = np.linspace(0.001, 1, 400)
y2, y3, yup = (f * FS) ** 2 * 100, (f * FS) ** 3 * 100, f * FS ** 2 * 100
bx.plot(f * 100, yup, color="#6B6B6B", lw=1.0, ls=":")
bx.plot(f * 100, y2, color="#1F1F1F", lw=1.5)
bx.plot(f * 100, y3, color="#1F1F1F", lw=1.5, ls="--")
obs = np.array([1.1, 5.5, 9.8])
bx.plot(obs, (obs / 100 * FS) ** 2 * 100, "o", ms=4.5, mfc=NULL_FILL, mec="#1F1F1F", mew=0.9, zorder=3)
bx.set_yscale("log")
bx.set_ylim(1e-3, 100)
bx.set_xlim(0, 100)
bx.yaxis.set_major_locator(FixedLocator([1e-3, 1e-2, 1e-1, 1, 10, 100]))
bx.set_yticklabels(["0.001", "0.01", "0.1", "1", "10", "100"])
bx.yaxis.set_minor_locator(NullLocator())
bx.set_xticks([0, 20, 40, 60, 80, 100])
bx.set_xlabel("Edited alleles in the pool (%)")
bx.set_ylabel("Cells with no working copy (%)")
bx.set_title("Null cells rise with the square\nof the editing (2 copies)", loc="left")
best = (F_EDIT * FS) ** 2 * 100
bx.annotate(f"your best pool: 9.8 %\n→ {best:.1f} % of cells", xy=(9.8, best), xytext=(16, 0.012),
            fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.6, color="#1F1F1F"), ha="left", va="center")
hi = (0.6 * FS) ** 2 * 100
bx.annotate(f"60 % → {hi:.0f} %\n(1 clone in {round(100 / hi)})", xy=(60, hi), xytext=(58, 1.2),
            fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.6, color="#1F1F1F"), ha="left", va="center")
bx.legend(handles=[Line2D([], [], color="#1F1F1F", lw=1.5, label="2 copies"),
                   Line2D([], [], color="#1F1F1F", lw=1.5, ls="--", label="3 copies"),
                   Line2D([], [], color="#6B6B6B", lw=1.0, ls=":", label="upper limit: all edits\nin the same cells")],
          loc="lower right", fontsize=7, handlelength=2.2, borderaxespad=0.2)
fig.text(0.005, 0.985, "a", fontsize=10, fontweight="bold", va="top")
fig.text(0.535, 0.985, "b", fontsize=10, fontweight="bold", va="top")
handles = [Patch(fc=COLS[0], ec="none", label="unedited allele"),
           Patch(fc=COLS[1], ec="none", label="in-frame indel (protein kept)"),
           Patch(fc=COLS[2], ec="none", label="frameshift (copy broken)"),
           Patch(fc=NULL_FILL, ec="#1F1F1F", lw=1.2, label="cell with no working copy")]
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.02, 0.0), ncol=4, handlelength=1.2, columnspacing=1.4)
fig.savefig(OUT)
print("saved", OUT)
