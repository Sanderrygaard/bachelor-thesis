"""Where the round 3 GP100 editing in FM93/2 sits: at the GP100_Benchling cut, not the GP100_Addgene cut.

Usage: python gp100_round3_benchling_evidence.py path/to/DATA/Sanger_seq_KOs [output.png]
Needs numpy, scipy, matplotlib and ko_tide_figures.py in the same folder (its TIDE functions are reused,
without running its figures). Writes gp100_round3_benchling_evidence.png next to this script unless an
output path is given.

(a) Aberrant signal (% of the peak signal at each WT base call carried by the other three bases), 15-base
    rolling mean, for the round 3 FM93/2 pool (EF75122838) and unedited FM93/2 (EF75306248).
(b) The four dye channels around the Benchling cut, cut off at 8 % of the median peak height.
(c) TIDE indel sizes (-10 to +10 bp) at the Benchling site for round 3 and the round 2 FM93/2 pool
    (EF75306251); grey band: the largest single-size value among 6 WT-vs-WT pairs.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SANGER = sys.argv[1] if len(sys.argv) > 1 else str(HERE.parent / "DATA" / "Sanger_seq_KOs")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "gp100_round3_benchling_evidence.png"

# Reuse the functions of ko_tide_figures.py (everything before its analysis loop).
src = (HERE / "ko_tide_figures.py").read_text()
src = src[:src.index("rows, VAL, PROFILE = []")]
_argv = sys.argv
sys.argv = ["ko_tide_figures.py", SANGER, str(HERE)]
lib = {"__name__": "ko_tide_lib", "__file__": str(HERE / "ko_tide_figures.py")}
exec(compile(src, "ko_tide_figures.py", "exec"), lib)
sys.argv = _argv
trace, find_cut, best_offset, GUIDE, read_abif, TRACES = (lib[k] for k in
    ("trace", "find_cut", "best_offset", "GUIDE", "read_abif", "TRACES"))

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "legend.frameon": False, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})


def spectrum(ctrl, samp, guide, indel=10, align_len=80, right_trim=20):
    cut = find_cut(ctrl.seq, guide)
    off = best_offset(ctrl, samp, max(cut - 10 - align_len, 10), cut - 10)
    d_lo, d_hi = cut + indel + 5, min(ctrl.n - indel - right_trim, samp.n - off - right_trim)
    sizes = list(range(-indel, indel + 1))
    y = samp.frac[np.arange(d_lo, d_hi) + off].ravel()
    A = np.column_stack([ctrl.frac[np.arange(d_lo, d_hi) - d].ravel() for d in sizes])
    x, _ = nnls(A, y)
    r2 = 1 - ((y - A @ x) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return dict(zip(sizes, x / x.sum() * r2 * 100)), cut, off


def raw(no):
    t = read_abif(TRACES[no])
    order = t["FWO_1"]
    return {order[i]: t[f"DATA{9 + i}"].astype(float) for i in range(4)}, np.asarray(t["PLOC2"]), t["PBAS2"]


def roll(v, k=15):
    return np.convolve(v, np.ones(k) / k, mode="same")


WT, R3, R2 = trace("EF75306248"), trace("EF75122838"), trace("EF75306251")
BL, AD = GUIDE["GP100 Benchling"], GUIDE["GP100 Addgene"]
s3, cut_bl, off3 = spectrum(WT, R3, BL)
s2, _, _ = spectrum(WT, R2, BL)
cut_ad = find_cut(WT.seq, AD)
bg = {}
for a, b in [("EF75306247", "EF75306248"), ("EF75306249", "EF75306248"), ("EF75306248", "EF75306247"),
             ("EF75306248", "EF75306249"), ("EF75306247", "EF75306249"), ("EF75306249", "EF75306247")]:
    for d, v in spectrum(trace(a), trace(b), BL)[0].items():
        if d:
            bg[d] = max(bg.get(d, 0), v)
bgmax = max(bg.values())

cb = np.array(["ACGT".index(c) if c in "ACGT" else -1 for c in WT.seq])
idx = np.arange(max(0, -off3), min(WT.n, R3.n - off3))
idx = idx[cb[idx] >= 0]
ab_k = (1 - R3.frac[idx + off3, cb[idx]]) * 100
ab_w = (1 - WT.frac[idx, cb[idx]]) * 100
x = idx - cut_bl
keep = (x >= -160) & (x <= 215)

KO_C, WT_C = "#E69F00", "#8C8C8C"
BASE_C = {"A": "#009E73", "C": "#0072B2", "G": "#1F1F1F", "T": "#D55E00"}
fig = plt.figure(figsize=(7.2, 5.8))
gsp = fig.add_gridspec(2, 2, height_ratios=[1, 1.2], width_ratios=[1.25, 1], hspace=0.5, wspace=0.36,
                       left=0.08, right=0.98, top=0.94, bottom=0.08)
ax = fig.add_subplot(gsp[0, :])
ax.plot(x[keep], roll(ab_w)[keep], color=WT_C, lw=1.2, label="unedited FM93/2")
ax.plot(x[keep], roll(ab_k)[keep], color=KO_C, lw=1.5, label="round 3 FM93/2 pool")
for c, lab in ((cut_ad, "Addgene cut"), (cut_bl, "Benchling cut")):
    ax.axvline(c - cut_bl, color="#1F1F1F", lw=0.8, ls="--")
    ax.text(c - cut_bl - 3, 3.65, lab, fontsize=7, va="top", ha="right")
ax.set_xlim(-160, 215)
ax.set_ylim(0, 3.8)
ax.set_xticks(range(-150, 201, 50))
ax.set_xlabel("Position in the read relative to the Benchling cut (bp)")
ax.set_ylabel("Aberrant signal (%)")
ax.set_title("The mixed signal rises at the Benchling cut, not at the Addgene cut", loc="left")
ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.93), fontsize=7, handlelength=1.6)
ax.text(-0.07, 1.06, "a", transform=ax.transAxes, fontsize=10, fontweight="bold")

lo_b, hi_b = cut_bl - 10, cut_bl + 14
inner = gsp[1, 0].subgridspec(2, 1, hspace=0.12)
for k, (no, lab, off_) in enumerate([("EF75306248", "unedited", 0), ("EF75122838", "round 3 pool", off3)]):
    bxk = fig.add_subplot(inner[k])
    ch, ploc, bases = raw(no)
    s0, s1 = ploc[lo_b + off_] - 6, ploc[hi_b + off_] + 6
    xs = np.arange(s0, s1)
    top = np.median([max(ch[b][p] for b in "ACGT") for p in ploc[lo_b + off_:hi_b + off_]])
    for b in "ACGT":
        bxk.plot(xs, np.minimum(ch[b][s0:s1] / top * 100, 8), color=BASE_C[b], lw=0.8)
    bxk.axvline((ploc[cut_bl - 1 + off_] + ploc[cut_bl + off_]) / 2, color="#1F1F1F", lw=0.8, ls="--")
    for i in range(lo_b, hi_b + 1):
        bxk.text(ploc[i + off_], 8.5, bases[i + off_], color=BASE_C.get(bases[i + off_], "#1F1F1F"),
                 fontsize=6.5, ha="center", va="bottom")
    bxk.set_ylim(0, 10.5)
    bxk.set_xlim(s0, s1)
    bxk.set_xticks([])
    bxk.set_yticks([0, 4, 8])
    bxk.text(1.02, 0.45, lab, transform=bxk.transAxes, fontsize=7, va="center", ha="left", rotation=270,
             color="#6B6B6B" if k == 0 else "#9A6700")
    bxk.set_ylabel("Signal (%)")
    if k == 0:
        bxk.set_title("Small extra peaks appear after the cut", loc="left")
        bxk.text(-0.17, 1.12, "b", transform=bxk.transAxes, fontsize=10, fontweight="bold")
    else:
        bxk.set_xlabel("Bases around the Benchling cut (dashed);\npeaks cut off at 8 % of their height")

sizes = np.arange(-10, 11)
v3 = np.array([s3[d] if d else 0 for d in sizes])
v2 = np.array([s2[d] if d else 0 for d in sizes])
cx = fig.add_subplot(gsp[1, 1])
cx.axhspan(0, bgmax, color="#DDDDDD", lw=0)
cx.bar(sizes - 0.2, v3, width=0.4, color=KO_C, ec="none", label="round 3 pool (2.6 %)")
cx.bar(sizes + 0.2, v2, width=0.4, fc="white", ec="#1F1F1F", lw=0.6, label="round 2 pool (3.4 %)")
cx.set_xticks([-10, -5, -3, -1, 1, 3, 5, 10])
cx.set_xlim(-10.8, 10.8)
cx.set_ylim(0, 2.0)
cx.set_xlabel("Indel size (bp)")
cx.set_ylabel("Share of reads (%)")
cx.set_title("Indel sizes at the Benchling site", loc="left")
cx.legend(loc="upper right", fontsize=7, handlelength=1.0)
cx.text(10.6, bgmax + 0.03, "WT background", fontsize=7, ha="right", va="bottom", color="#6B6B6B")
cx.text(-0.24, 1.06, "c", transform=cx.transAxes, fontsize=10, fontweight="bold")
fig.savefig(OUT)
print("saved", OUT)
