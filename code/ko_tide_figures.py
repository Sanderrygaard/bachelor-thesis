"""CRISPR KO editing from Sanger traces: uniform TIDE-style re-analysis and figures.

Re-implements the TIDE decomposition (Brinkman et al. 2014, Nucleic Acids Res 42:e168,
doi:10.1093/nar/gku936) so that every KO/WT pair is analysed with identical settings.

Usage:
    python ko_tide_figures.py [SANGER_FOLDER] [OUT_FOLDER]
Defaults: SANGER_FOLDER = ../DATA/Sanger_seq_KOs next to this script's folder,
          OUT_FOLDER    = this script's folder.
Writes: ko_tide_efficiency.pdf, ko_tide_trace_qc.pdf, ko_tide_indels_qc.pdf (both on one page), tide_per_guide_site.csv
Needs: numpy, pandas, scipy, matplotlib.
"""
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
SANGER = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "DATA" / "Sanger_seq_KOs"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE

# ----------------------------------------------------------------- ABIF reader
def read_abif(path):
    raw = Path(path).read_bytes()
    assert raw[:4] == b"ABIF", f"{path} is not an ABIF file"
    def entry(off):
        name, number, etype, esize, nel, dsize, doff = struct.unpack(">4sIhhIII", raw[off:off + 24])
        return name.decode("latin-1"), number, etype, nel, dsize, doff, off
    _, _, _, nel, _, doff, _ = entry(6)
    tags = {}
    for i in range(nel):
        name, number, etype, n, dsize, d, off = entry(doff + 28 * i)
        data = raw[off + 20: off + 24] if dsize <= 4 else raw[d: d + dsize]
        if etype == 4:
            val = np.array(struct.unpack(f">{n}h", data[:2 * n]))
        elif etype == 2:
            val = data[:n].decode("latin-1")
        elif etype == 18:
            val = data[1:].decode("latin-1", "replace")
        else:
            val = data
        tags[f"{name}{number}"] = val
    return tags


class Trace:
    """Base calls and the fraction of signal in A, C, G, T at each called peak."""
    def __init__(self, path):
        t = read_abif(path)
        order = t["FWO_1"]
        chans = {order[i]: t[f"DATA{9 + i}"].astype(float) for i in range(4)}
        self.seq = t["PBAS2"]
        ploc = np.clip(np.asarray(t["PLOC2"]), 0, len(chans["A"]) - 1)
        peaks = np.vstack([chans[b][ploc] for b in "ACGT"]).T
        tot = peaks.sum(1, keepdims=True)
        tot[tot <= 0] = 1.0
        self.frac = peaks / tot
        self.n = len(self.seq)


def revcomp(s):
    return s.translate(str.maketrans("ACGTN", "TGCAN"))[::-1]


def find_cut(seq, guide, max_mm=3):
    """Number of read bases 5' of the Cas9 break (3 bp from the PAM)."""
    best = None
    for strand, g in (("+", guide), ("-", revcomp(guide))):
        for i in range(len(seq) - len(g) + 1):
            mm = sum(a != b for a, b in zip(seq[i:i + len(g)], g))
            if best is None or mm < best[0]:
                best = (mm, i, strand)
    mm, i, strand = best
    if mm > max_mm:
        return None
    return i + 17 if strand == "+" else i + 3


def best_offset(ctrl, samp, lo, hi, search=250):
    cs = ctrl.seq[lo:hi]
    best = (-1.0, 0)
    for o in range(-search, search + 1):
        if lo + o < 0 or hi + o > samp.n:
            continue
        ident = sum(x == y for x, y in zip(cs, samp.seq[lo + o:hi + o])) / len(cs)
        if ident > best[0]:
            best = (ident, o)
    return best[1]


def tide(ctrl, samp, guide, indel=10, align_len=80, right_trim=20, right_max=None):
    """TIDE decomposition. Returns indel %, R2, unedited %, and the aberrant-signal profile."""
    cut = find_cut(ctrl.seq, guide)
    a_lo, a_hi = max(cut - 10 - align_len, 10), cut - 10
    off = best_offset(ctrl, samp, a_lo, a_hi)
    d_lo = cut + indel + 5
    d_hi = min(ctrl.n - indel - right_trim, samp.n - off - right_trim)
    if right_max is not None:
        d_hi = min(d_hi, cut + right_max)
    sizes = list(range(-indel, indel + 1))
    y = samp.frac[np.arange(d_lo, d_hi) + off].ravel()
    A = np.column_stack([ctrl.frac[np.arange(d_lo, d_hi) - d].ravel() for d in sizes])
    x, _ = nnls(A, y)
    r2 = 1 - ((y - A @ x) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    pct = dict(zip(sizes, x / x.sum() * r2 * 100))
    cidx = np.arange(max(0, -off), min(ctrl.n, samp.n - off))
    cbase = np.array(["ACGT".index(b) if b in "ACGT" else -1 for b in ctrl.seq])
    cidx = cidx[cbase[cidx] >= 0]
    ab_s = (1 - samp.frac[cidx + off, cbase[cidx]]) * 100
    ab_c = (1 - ctrl.frac[cidx, cbase[cidx]]) * 100
    rel = cidx - cut
    noise = float(np.median(ab_s[(rel >= -50) & (rel < -10)]))
    top = sorted(((d, v) for d, v in pct.items() if d != 0), key=lambda z: -z[1])[:2]
    return {"indel_pct": r2 * 100 - pct[0], "R2": r2, "wt_pct": pct[0], "cut": cut,
            "top_indels": "; ".join(f"{d:+d} ({v:.1f} %)" for d, v in top),
            "noise_before_cut_pct": noise, "rel": rel, "ab_s": ab_s, "ab_c": ab_c}


def gp100_dropout(ctrl, samp, guide_bl, small=20, big=range(-94, -73), trim=20):
    """Fraction of alleles that lost the 84-bp fragment between the two GP100 cut sites: decomposition
    downstream of the Benchling cut with small indels +/-20 bp and deletions of 74-94 bp."""
    cut = find_cut(ctrl.seq, guide_bl)
    off = best_offset(ctrl, samp, cut - 90, cut - 10)
    sizes = list(range(-small, small + 1)) + list(big)
    d_lo = cut + small + 15
    d_hi = min(ctrl.n - abs(min(big)) - trim, samp.n - off - trim)
    y = samp.frac[np.arange(d_lo, d_hi) + off].ravel()
    A = np.column_stack([ctrl.frac[np.arange(d_lo, d_hi) - d].ravel() for d in sizes])
    x, _ = nnls(A, y)
    r2 = 1 - ((y - A @ x) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    pct = x / x.sum() * r2 * 100
    return float(sum(p for d, p in zip(sizes, pct) if d <= min(big) + 20))


def mock_cut(ctrl, samp, guide, shift=90, indel=10):
    """The same decomposition with a pretend cut 'shift' bp before the real (first) cut. The window
    ends 10 bp before the real cut, where Cas9 cannot have changed the sequence, so the 'indel %'
    that comes out is the trace's own false-positive level."""
    cut = find_cut(ctrl.seq, guide)
    pc = cut - shift
    off = best_offset(ctrl, samp, max(pc - 80, 10), pc - 10)
    d_lo, d_hi = pc + indel + 5, cut - 10
    sizes = list(range(-indel, indel + 1))
    y = samp.frac[np.arange(d_lo, d_hi) + off].ravel()
    A = np.column_stack([ctrl.frac[np.arange(d_lo, d_hi) - d].ravel() for d in sizes])
    x, _ = nnls(A, y)
    r2 = 1 - ((y - A @ x) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return r2 * 100 - (x[sizes.index(0)] / x.sum() * r2 * 100)


# ------------------------------------------------------------------ the pairs
GUIDE = {"GP100 Addgene": "CAATACTGGCAAGTTCTAGG", "GP100 Benchling": "GTGACTGTCTACCATCGCCG",
         "PRAME Addgene": "GGGAAATGTAGGAAGATGCA", "PRAME CHOPCHOP": "GCCGGCAGTTAGTTATTGAG"}
GP_SITE_GAP = 84          # bp between the two GP100 cut sites
QC_MAX_NOISE = 1.0        # % median aberrant signal 10-50 bp before the cut
RUN3_NOTE = {("GP100 Benchling", "EF75122838")}   # run 3 used the Addgene guide only (protocol)
# The bar figure shows one trace per cell line and run; these traces are left out of it (they stay in the CSV
# and the appendix table): 176, FM93/2 GP100 run 1, failed QC while 180 of the same pool passed; 177-179, the
# PRAME reads of 30 Oct, replaced by the 13 Nov reads of all three cell lines.
FIG_LEAVE_OUT = {"EF75306176", "EF75306177", "EF75306178", "EF75306179"}

# (run group, bar label, cell line, KO trace no., WT trace no.); None = trace not analysable.
# Run 1, sequenced 30 Oct: genomic DNA existed only for FM3 GP100, FM3 PRAME and FM93/2 GP100 KO
# (protocol, 19 Oct), so all PRAME traces are FM3; traces 176 and 180 are both FM93/2 GP100.
R1A, R1B = "Run 1\n30 Oct", "Run 1\n13 Nov"
GP = [(R1A, "FM3", "FM3", "EF75306175", "EF75306247"), (R1A, "FM93/2", "FM93/2", "EF75306176", "EF75306248"),
      (R1A, "FM93/2", "FM93/2", "EF75306180", "EF75306248"),
      ("Run 2", "FM3", "FM3", "EF75306250", "EF75306247"), ("Run 2", "FM93/2", "FM93/2", "EF75306251", "EF75306248"),
      ("Run 2", "A375", "A375", "EF75306252", "EF75306249"), ("Run 3", "FM93/2", "FM93/2", "EF75122838", "EF75306248")]
PANELS = {
    "GP100 Addgene": GP, "GP100 Benchling": GP,
    "NY-ESO-1": [("Run 2", "FM3", "FM3", None, None), ("Run 2", "FM93/2", "FM93/2", None, None),
                 ("Run 3", "FM93/2", "FM93/2", None, None)],
    "PRAME Addgene": [(R1A, "FM3", "FM3", "EF75306177", "EF75306213"), (R1A, "FM3", "FM3", "EF75306178", "EF75306213"),
                      (R1B, "FM3", "FM3", "EF75306214", "EF75306213"), (R1B, "FM93/2", "FM93/2", "EF75306216", "EF75306215"),
                      (R1B, "A375", "A375", "EF75306218", "EF75306217"),
                      ("Run 2", "FM3", "FM3", "EF75306237", "EF75306213"), ("Run 2", "FM93/2", "FM93/2", "EF75306238", "EF75306215"),
                      ("Run 2", "A375", "A375", "EF75306239", "EF75306217"), ("Run 3", "A375", "A375", "EF75122837", "EF75306217")],
    "PRAME CHOPCHOP": [(R1A, "FM3", "FM3", "EF75306179", "EF75306219"),
                       (R1B, "FM3", "FM3", "EF75306220", "EF75306219"), (R1B, "FM93/2", "FM93/2", "EF75306222", "EF75306221"),
                       (R1B, "A375", "A375", "EF75306224", "EF75306223"),
                       ("Run 2", "FM3", "FM3", "EF75306240", "EF75306219"), ("Run 2", "FM93/2", "FM93/2", "EF75306241", "EF75306221"),
                       ("Run 2", "A375", "A375", "EF75306242", "EF75306223")],
}
WT_SETS = {"GP100 Addgene": ["EF75306247", "EF75306248", "EF75306249"],
           "PRAME Addgene": ["EF75306213", "EF75306215", "EF75306217"],
           "PRAME CHOPCHOP": ["EF75306219", "EF75306221", "EF75306223"]}
TRACES = {p.stem.split("_")[-1]: p for p in SANGER.rglob("*.ab1")}
_cache = {}
def trace(no):
    if no not in _cache:
        _cache[no] = Trace(TRACES[no])
    return _cache[no]


# Second QC limit: the highest mock-cut value of any WT-vs-WT pair (two different WT traces of one amplicon)
MOCK_MAX = max(mock_cut(trace(a), trace(b), GUIDE[g]) for g, ids in WT_SETS.items()
               for a in ids for b in ids if a != b)

rows, VAL, PROFILE = [], {}, {}
for panel, bars in PANELS.items():
    for run, lab, line, ko, wt in bars:
        if ko is None:
            continue
        kw = {"right_max": GP_SITE_GAP - 5} if panel == "GP100 Addgene" else {}
        r = tide(trace(wt), trace(ko), GUIDE[panel], **kw)
        # QC is a property of the trace: always judged before the first cut site in the amplicon
        first = "GP100 Addgene" if panel.startswith("GP100") else panel
        qc_ref = r if panel != "GP100 Benchling" else tide(trace(wt), trace(ko), GUIDE[first])
        mock = mock_cut(trace(wt), trace(ko), GUIDE[first])
        ok = (qc_ref["noise_before_cut_pct"] <= QC_MAX_NOISE) and (mock <= MOCK_MAX)
        VAL[(panel, ko)] = (r["indel_pct"], ok)
        if panel == "GP100 Addgene":
            PROFILE[ko] = qc_ref
        rows.append({"guide": panel, "run": run.replace("\n", " "),
                     "cell_line": line,
                     "KO_trace": ko, "WT_trace": wt, "indel_pct": round(r["indel_pct"], 2), "R2": round(r["R2"], 3),
                     "unedited_pct": round(r["wt_pct"], 1), "top_indels": r["top_indels"],
                     "noise_before_cut_pct": round(qc_ref["noise_before_cut_pct"], 2),
                     "mock_cut_pct": round(mock, 2), "qc_pass": ok,
                     "dropout_84bp_pct": round(gp100_dropout(trace(wt), trace(ko), GUIDE["GP100 Benchling"]), 2)
                     if panel == "GP100 Benchling" else np.nan})
pd.DataFrame(rows).to_csv(OUT / "tide_per_guide_site.csv", index=False)
print(f"QC limits: pre-cut noise <= {QC_MAX_NOISE} %, mock cut <= {MOCK_MAX:.2f} % (highest WT-vs-WT value)")

# --------------------------------------------------------------------- style
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                     "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "axes.titlelocation": "left",
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.direction": "out",
                     "ytick.direction": "out", "pdf.fonttype": 42, "ps.fonttype": 42,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
COL = {"FM3": "#0072B2", "FM93/2": "#E69F00", "A375": "#009E73", "?": "#8C8C8C"}
TITLE = {"GP100 Addgene": "GP100, Addgene guide", "GP100 Benchling": "GP100, Benchling guide",
         "NY-ESO-1": "NY-ESO-1", "PRAME Addgene": "PRAME, Addgene guide", "PRAME CHOPCHOP": "PRAME, CHOPCHOP guide"}
GAP = 1.0


def groups(panel):
    out = []
    for run, lab, line, ko, wt in PANELS[panel]:
        if ko in FIG_LEAVE_OUT:
            continue
        run = run.split("\n")[0]            # "Run 1" without the sequencing date
        if not out or out[-1][0] != run:
            out.append((run, []))
        out[-1][1].append((lab, line, ko))
    return out


def width(panel):
    g = groups(panel)
    return sum(len(b) for _, b in g) + GAP * (len(g) - 1) + 0.9


def draw(ax, panel, first, yb=-0.38):        # yb: run brackets, axes fraction
    x = 0.0
    for run, bars in groups(panel):
        g0 = x
        for lab, line, ko in bars:
            if ko is None:
                ax.text(x, 0.4, "n.a.", rotation=90, ha="center", va="bottom", fontsize=7, color="#6B6B6B")
            else:
                v, ok = VAL[(panel, ko)]
                if ok:
                    ax.bar(x, v, width=0.78, zorder=2, color=COL[line], edgecolor=COL[line], lw=0.6)
                    note = "†" if (panel, ko) in RUN3_NOTE else ""
                    ax.text(x, v + 0.4, ("<0.1" if v < 0.05 else f"{v:.1f}") + note, rotation=90,
                            ha="center", va="bottom", fontsize=7)
                else:
                    ax.text(x, 0.4, "QC fail", rotation=90, ha="center", va="bottom", fontsize=7, color="#6B6B6B")
            ax.text(x, -0.8, lab, rotation=90, ha="center", va="top", fontsize=7, clip_on=False)
            x += 1
        ax.annotate("", xy=(g0 - 0.4, yb), xytext=(x - 0.6, yb), xycoords=("data", "axes fraction"),
                    textcoords=("data", "axes fraction"), arrowprops=dict(arrowstyle="-", lw=0.6), annotation_clip=False)
        ax.annotate(run, xy=((g0 + x - 1) / 2, yb - 0.03), xycoords=("data", "axes fraction"), ha="center", va="top",
                    fontsize=7, linespacing=1.05, annotation_clip=False)
        x += GAP
    ax.set_xlim(-0.75, x - GAP - 0.15)
    ax.set_ylim(0, 20)
    ax.set_xticks([])
    ax.set_title(TITLE[panel], pad=4)
    if first:
        ax.set_ylabel("Indel frequency (%)")
    else:
        ax.tick_params(labelleft=False)


# ------------------------------------------------------------- figure 1: bars
# Methods:
# 1. Each KO Sanger trace was decomposed against a WT trace of the same amplicon with a Python re-implementation of TIDE (Brinkman et al. 2014): NNLS fit of indels -10 to +10 bp, alignment offset from the 80 bp before the cut, indel frequency = 100 x R^2 minus the unedited fraction.
# 2. The GP100 amplicon holds both GP100 cut sites, 84 bp apart: the Addgene site was read in the window between the two cuts, the Benchling site from 15 bp after its cut to 20 bp before the read end; PRAME guides sit in separate amplicons (PR1, PR2).
# 3. A trace failed QC (no bar, "QC fail") when its median aberrant signal 10-50 bp before the first cut exceeded 1 %, or when the same decomposition run on a pretend cut 90 bp upstream gave more indels than any WT-vs-WT pair.
# 4. NY-ESO-1 traces were mixed from about 100 bp in every WT and KO read and could not be aligned to a WT control (n.a.).
# 5. One trace per bar and one bar per cell line and run, one PCR per pool: for run 1, the PRAME reads of 13 Nov and, of two FM93/2 GP100 traces, the one that passed QC (180); the others are listed in tide_per_guide_site.csv. Dagger: run 3 used only the Addgene guide.
fig = plt.figure(figsize=(6.3, 5.2))
top, bot = ["GP100 Addgene", "GP100 Benchling", "NY-ESO-1"], ["PRAME Addgene", "PRAME CHOPCHOP"]
w_top, w_bot = [width(p) for p in top], [width(p) for p in bot]
tot = max(sum(w_top), sum(w_bot) + 6)
gs = fig.add_gridspec(2, 1, hspace=0.95)
g1 = gs[0].subgridspec(1, 4, width_ratios=w_top + [tot - sum(w_top)], wspace=0.08)
g2 = gs[1].subgridspec(1, 3, width_ratios=w_bot + [tot - sum(w_bot)], wspace=0.08)
axes = [fig.add_subplot(g1[0, i]) for i in range(3)] + [fig.add_subplot(g2[0, i]) for i in range(2)]
for ax, panel, first in zip(axes, top + bot, [True, False, False, True, False]):
    draw(ax, panel, first)
lg = fig.add_subplot(g2[0, 2])
lg.axis("off")
handles = [Patch(facecolor=COL[k], edgecolor=COL[k], label=k) for k in ("FM3", "FM93/2", "A375")]
lg.legend(handles=handles, loc="center left", handlelength=1.3, borderaxespad=0, labelspacing=0.7)
fig.canvas.draw()                    # centre the title over everything the saved (tight) figure will show
bb = fig.get_tightbbox(fig.canvas.get_renderer())
fig.text((bb.x0 + bb.x1) / 2 / fig.get_figwidth(), 0.995, "Indel analysis of the three knockout rounds",
         ha="center", va="top", fontsize=11)
for ax, letter in ((axes[0], "a"), (axes[3], "b")):
    ax.text(-0.42 if letter == "a" else -0.32, 1.08, letter, transform=ax.transAxes, fontsize=10,
            fontweight="bold", ha="left", va="bottom")
fig.savefig(OUT / "ko_tide_efficiency.pdf")
FIG1 = fig

# ---------------------------------------------------- figure 2: trace quality
# Methods: ko_tide_trace_qc.pdf
# 1. For each base of the WT read, the aberrant signal is 100 minus the percentage of peak height carried by the WT base call, in the KO trace (black) and its WT control (grey); a 9-base rolling mean is plotted.
# 2. Positions are given relative to the Addgene GP100 cut; the Benchling cut lies 84 bp further on. The grey band (75-10 bp before the first cut) is the pre-cut control region: the median noise check uses its last 40 bp, the mock-cut decomposition all of it.
# 3. Three GP100 traces: FM3 run 2 (edited), A375 run 2 (unedited) and FM3 run 1, trace 175 (failed QC).
def smooth(v, k=9):
    return np.convolve(v, np.ones(k) / k, mode="same")


EX = [("EF75306250", "Edited: FM3, run 2"), ("EF75306252", "Unedited: A375, run 2"),
      ("EF75306175", "Failed QC: FM3, run 1")]
fig2, axs = plt.subplots(1, 3, figsize=(6.3, 2.0), sharey=True, gridspec_kw={"wspace": 0.08})
for j, (ko, ttl) in enumerate(EX):
    p, ax = PROFILE[ko], axs[j]
    m = (p["rel"] >= -130) & (p["rel"] <= 230)
    ax.axvspan(-75, -10, color="#E6E6E6", lw=0, zorder=0)
    ax.plot(p["rel"][m], smooth(p["ab_c"])[m], color="#9E9E9E", lw=0.8, label="WT control")
    ax.plot(p["rel"][m], smooth(p["ab_s"])[m], color="black", lw=0.8, label="KO trace")
    for c in (0, GP_SITE_GAP):
        ax.axvline(c, color="#B2182B", lw=0.7, ls="--")
    ax.set_xlim(-130, 230)
    ax.set_ylim(0, 42)
    ax.set_xticks([-100, 0, 100, 200])
    ax.set_title(ttl, pad=3)
axs[0].set_ylabel("Aberrant signal (%)")
axs[1].set_xlabel("Position relative to the Addgene GP100 cut (bp)")
axs[0].legend(loc="upper left", handlelength=1.2, borderaxespad=0.1)
axs[1].text(-3, 41, "Addgene\ncut", ha="right", va="top", fontsize=7, color="#B2182B", linespacing=1.0)
axs[1].text(GP_SITE_GAP + 3, 41, "Benchling\ncut", ha="left", va="top", fontsize=7, color="#B2182B", linespacing=1.0)
axs[1].text(-42, 18, "pre-cut\ncontrol", ha="center", va="bottom", fontsize=7, color="#6B6B6B", linespacing=1.0)
fig2.canvas.draw()
bb2 = fig2.get_tightbbox(fig2.canvas.get_renderer())
fig2.text((bb2.x0 + bb2.x1) / 2 / fig2.get_figwidth(), 1.09, "Visual representation of indel quality control",
          ha="center", va="top", fontsize=11)
fig2.savefig(OUT / "ko_tide_trace_qc.pdf")
FIG2 = fig2

# ------------------------------------------- figure 3: indel frequency and trace QC on one page
# Methods: ko_tide_indels_qc.pdf
# 1. Panels b-c: each KO Sanger trace was decomposed against a WT trace of the same amplicon with a Python re-implementation of TIDE (Brinkman et al. 2014); the GP100 amplicon holds both GP100 cut sites, 84 bp apart, read in separate windows; PRAME guides sit in separate amplicons.
# 2. A trace failed QC ("QC fail") when its median aberrant signal 10-50 bp before the first cut exceeded 1 %, or when the same decomposition on a pretend cut 90 bp upstream gave more indels than any WT-vs-WT pair; NY-ESO-1 traces could not be aligned (n.a.).
# 3. One trace per bar and one bar per cell line and run, one PCR per pool; dagger: run 3 used only the Addgene guide according to the protocol.
# 4. Panel a: aberrant signal per base (100 minus the percentage of peak height carried by the WT base call) of the KO trace (black) and its WT control (grey), 9-base rolling mean, for three GP100 traces: FM3 run 2 (edited), A375 run 2 (unedited), FM3 run 1 (failed QC).
fig3 = plt.figure(figsize=(6.3, 6.7))
sf_bot, sf_top = fig3.subfigures(2, 1, height_ratios=[2.05, 4.65])   # trace QC on top, indel bars below
gs3 = sf_top.add_gridspec(2, 1, hspace=1.0, top=0.905, bottom=0.17, left=0.125, right=0.97)
h1 = gs3[0].subgridspec(1, 4, width_ratios=w_top + [tot - sum(w_top)], wspace=0.08)
h2 = gs3[1].subgridspec(1, 3, width_ratios=w_bot + [tot - sum(w_bot)], wspace=0.08)
ax3 = [sf_top.add_subplot(h1[0, i]) for i in range(3)] + [sf_top.add_subplot(h2[0, i]) for i in range(2)]
for ax, panel, first in zip(ax3, top + bot, [True, False, False, True, False]):
    draw(ax, panel, first, yb=-0.46)
lg3 = sf_top.add_subplot(h2[0, 2])
lg3.axis("off")
lg3.legend(handles=handles, loc="center left", handlelength=1.3, borderaxespad=0, labelspacing=0.7)
qa = sf_bot.subplots(1, 3, sharey=True, gridspec_kw={"wspace": 0.08, "top": 0.74, "bottom": 0.25,
                                                      "left": 0.125, "right": 0.97})
for j, (ko, ttl) in enumerate(EX):
    pr, ax = PROFILE[ko], qa[j]
    m = (pr["rel"] >= -130) & (pr["rel"] <= 230)
    ax.axvspan(-75, -10, color="#E6E6E6", lw=0, zorder=0)
    ax.plot(pr["rel"][m], smooth(pr["ab_c"])[m], color="#9E9E9E", lw=0.8, label="WT control")
    ax.plot(pr["rel"][m], smooth(pr["ab_s"])[m], color="black", lw=0.8, label="KO trace")
    for c in (0, GP_SITE_GAP):
        ax.axvline(c, color="#B2182B", lw=0.7, ls="--")
    ax.set_xlim(-130, 230)
    ax.set_ylim(0, 42)
    ax.set_xticks([-100, 0, 100, 200])
    ax.set_title(ttl, pad=3)
qa[0].set_ylabel("Aberrant signal (%)")
qa[1].set_xlabel("Position relative to the Addgene GP100 cut (bp)")
qa[0].legend(loc="upper left", handlelength=1.2, borderaxespad=0.1)
qa[1].text(-3, 41, "Addgene\ncut", ha="right", va="top", fontsize=7, color="#B2182B", linespacing=1.0)
qa[1].text(GP_SITE_GAP + 3, 41, "Benchling\ncut", ha="left", va="top", fontsize=7, color="#B2182B", linespacing=1.0)
qa[1].text(-42, 18, "pre-cut\ncontrol", ha="center", va="bottom", fontsize=7, color="#6B6B6B", linespacing=1.0)
for ax, letter in ((qa[0], "a"), (ax3[0], "b"), (ax3[3], "c")):
    ax.annotate(letter, xy=(0, 1), xycoords="axes fraction", xytext=(-40, 9), textcoords="offset points",
                fontsize=10, fontweight="bold", ha="left", va="bottom")
fig3.canvas.draw()                   # centre both headers over everything the saved (tight) figure will show
bb3 = fig3.get_tightbbox(fig3.canvas.get_renderer())
cx3 = (bb3.x0 + bb3.x1) / 2 / fig3.get_figwidth()
sf_top.text(cx3, 0.995, "Indel analysis of the three knockout rounds", ha="center", va="top", fontsize=11,
            transform=sf_top.transSubfigure)
sf_bot.text(cx3, 0.99, "Visual representation of indel quality control", ha="center", va="top", fontsize=11,
            transform=sf_bot.transSubfigure)
fig3.savefig(OUT / "ko_tide_indels_qc.pdf")
FIG3 = fig3
