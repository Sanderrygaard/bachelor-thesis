"""B2M KO electroporation figure, redrawn from raw FCS files and the FlowJo workspace.

Usage: python b2m_ko_flow_figure.py path/to/181126_CC17_B2M_KO_stain
Needs numpy, pandas, scipy, matplotlib, flowutils. Writes b2m_ko_electroporation_flow.pdf next to this script.
Plots are FlowJo-style contours with outliers (equal-probability levels, 5 % per line).
Gates (FlowAI > cells > single cells > live > MHC-I-/+) are read from 19-Nov-2026.wsp;
percentages printed on the plots are FlowJo's own gate counts from the workspace.
"""
import os
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import flowutils.transforms as FT
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.path import Path as MPath
from scipy.ndimage import gaussian_filter

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
OUT = Path(__file__).with_name("b2m_ko_electroporation_flow.pdf")
W = 1.0
BIEX = {"Comp-FITC-A", "Comp-NIR-A", "FITC-A", "NIR-A"}
AI = {"Samples_A1_A01.fcs": "Samples_A1_A01.flowAI.ZILI.csv", "Samples_A2_A02.fcs": "Samples_A2_A02.flowAI.UTDZ.csv",
      "Samples_B1_B01.fcs": "Samples_B1_B01.flowAI.HWKM.csv", "Samples_B2_B02.fcs": "Samples_B2_B02.flowAI.NSSJ.csv",
      "Samples_C1_C01.fcs": "Samples_C1_C01.flowAI.QW3L.csv", "Samples_C2_C02.fcs": "Samples_C2_C02.flowAI.I3Q3.csv",
      "Specimen_001_FM3_stained.fcs": "Specimen_001_FM3_stained.flowAI.GQJ7.csv",
      "Specimen_001_FM93,2f,2_stained.fcs": "Specimen_001_FM93,2f,2_stained.flowAI.HXK7.csv",
      "Specimen_001_unstained_FM3.fcs": "Specimen_001_unstained_FM3.flowAI.EHG3.csv",
      "Specimen_001_Unstained_FM93,2f,2.fcs": "Specimen_001_Unstained_FM93,2f,2.flowAI.ZI0R.csv"}
LAYOUT = {"FM93/2": ["Samples_A2_A02.fcs", "Samples_B2_B02.fcs", "Samples_C2_C02.fcs",
                     "Specimen_001_Unstained_FM93,2f,2.fcs", "Specimen_001_FM93,2f,2_stained.fcs"],
          "FM3": ["Samples_A1_A01.fcs", "Samples_B1_B01.fcs", "Samples_C1_C01.fcs",
                  "Specimen_001_unstained_FM3.fcs", "Specimen_001_FM3_stained.fcs"]}
COLS = ["Program FF120", "Program CM137", "Program EH-100", "Unstained", "WT stained"]


def strip(t):
    return t.split("}")[-1]


def attr(el, name):
    for k, v in el.attrib.items():
        if k.split("}")[-1] == name:
            return v


def read_fcs(path):
    b = open(path, "rb").read()
    ts, te, ds, de = [int(b[i:i + 8]) for i in (10, 18, 26, 34)]
    txt = b[ts:te + 1].decode("latin1")
    parts = txt[1:].split(txt[0])
    kw = {parts[i].upper(): parts[i + 1] for i in range(0, len(parts) - 1, 2)}
    if ds == 0:
        ds, de = int(kw["$BEGINDATA"]), int(kw["$ENDDATA"])
    n, tot = int(kw["$PAR"]), int(kw["$TOT"])
    endian = "<" if kw["$BYTEORD"].startswith("1,2") else ">"
    arr = np.frombuffer(b[ds:de + 1], dtype=endian + "f4", count=n * tot).reshape(tot, n)
    return pd.DataFrame(arr.astype(float), columns=[kw[f"$P{i}N"] for i in range(1, n + 1)])


def L(v):
    return FT.logicle(np.asarray(v, float).reshape(-1, 1), [0], t=262144, m=4.5, w=W, a=0).ravel()


def disp(v, ch):
    return L(v) if ch in BIEX else v


def parse_gate(pop):
    ge = list([c for c in pop if strip(c.tag) == "Gate"][0])[0]
    out = {"type": strip(ge.tag), "dims": []}
    for d in ge:
        if strip(d.tag) == "dimension":
            nm = [attr(x, "name") for x in d if strip(x.tag) == "fcs-dimension"][0]
            out["dims"].append((nm, attr(d, "min"), attr(d, "max")))
    if out["type"] == "PolygonGate":
        out["verts"] = [[float(attr(c, "value")) for c in v] for v in ge if strip(v.tag) == "vertex"]
    if out["type"] == "EllipsoidGate":
        foci = [e for e in ge if strip(e.tag) == "foci"][0]
        edge = [e for e in ge if strip(e.tag) == "edge"][0]
        out["foci"] = [[float(attr(c, "value")) for c in v] for v in foci]
        out["edge"] = [[float(attr(c, "value")) for c in v] for v in edge]
    return out


root = ET.parse(D / "19-Nov-2026.wsp").getroot()
mats = {}
for m in root.iter():
    if strip(m.tag) == "spilloverMatrix":
        M = {attr(sp, "parameter"): {attr(c, "parameter"): float(attr(c, "value")) for c in sp if strip(c.tag) == "coefficient"}
             for sp in m if strip(sp.tag) == "spillover"}
        mats.setdefault(attr(m, "name"), M)
samples = {}
for s in root.iter():
    if strip(s.tag) != "Sample":
        continue
    ds = [c for c in s if strip(c.tag) == "DataSet"][0]
    fn = urllib.parse.unquote(attr(ds, "uri")).split("/")[-1]
    pops = []

    def walk(node, path):
        for ch in node:
            if strip(ch.tag) == "Subpopulations":
                for pop in ch:
                    if strip(pop.tag) == "Population":
                        p = path + [pop.get("name")]
                        pops.append(("/".join(p), int(pop.get("count")), parse_gate(pop)))
                        walk(pop, p)
    walk([c for c in s if strip(c.tag) == "SampleNode"][0], [])
    samples[fn] = pops


def fpath(fn):
    return D / fn if (D / fn).exists() else D / "96 Well - U bottom" / fn


def in_gate(df, g):
    d = [x[0] for x in g["dims"]]
    if g["type"] == "RectangleGate":
        m = np.ones(len(df), bool)
        for nm, lo, hi in g["dims"]:
            if lo is not None:
                m &= df[nm].values >= float(lo)
            if hi is not None:
                m &= df[nm].values < float(hi)
        return m
    if g["type"] == "PolygonGate":
        xy = np.c_[disp(df[d[0]].values, d[0]), disp(df[d[1]].values, d[1])]
        v = np.array(g["verts"])
        return MPath(np.c_[disp(v[:, 0], d[0]), disp(v[:, 1], d[1])]).contains_points(xy)
    if g["type"] == "EllipsoidGate":  # FlowJo stores ellipses in 256-channel display units
        xy = np.c_[df[d[0]].values, df[d[1]].values] / 1024.0
        f, e = np.array(g["foci"]), np.array(g["edge"])
        return np.linalg.norm(xy - f[0], axis=1) + np.linalg.norm(xy - f[1], axis=1) <= np.linalg.norm(e[0] - e[1])


def gate_sample(fn):
    df = read_fcs(fpath(fn))
    M, ch = mats["Compensation"], ["FITC-A", "NIR-A"]
    comp = df[ch].values @ np.linalg.inv(np.array([[M[a][b] for b in ch] for a in ch]))
    df["Comp-FITC-A"], df["Comp-NIR-A"] = comp[:, 0], comp[:, 1]
    df["FlowAI"] = pd.read_csv(D / "19-Nov-2026" / "FlowAI" / AI[fn])["FlowAI"].values
    masks = {}
    for path, _, g in samples[fn]:
        parent = "/".join(path.split("/")[:-1])
        masks[path] = (masks[parent] if parent else np.ones(len(df), bool)) & in_gate(df, g)
    return df, masks


def stats(fn):
    pops = samples[fn]
    sc2 = [c for p, c, g in pops if p.endswith("Single Cells/Single Cells")][0]
    live_c, live_g = [(c, g) for p, c, g in pops if p.endswith("/LIVE")][0]
    neg = [c for p, c, g in pops if p.endswith("MHC negative")][0]
    pos = [c for p, c, g in pops if p.split("/")[-1].startswith("MHC pos")][0]
    return dict(pct_live=100 * live_c / sc2, pct_neg=100 * neg / live_c, pct_pos=100 * pos / live_c,
                nir_max=float(live_g["dims"][0][2]))


LINE_COL = {"FM93/2": "#B97A00", "FM3": "#0072B2"}   # darker shades of the KO-figure colours


def contour_outliers(ax, x, y, xr, yr, color, nbins=200, sigma=2.0, step=0.05, outer=0.02):
    """FlowJo-style 'contour with outliers': equal-probability contours on the display scale
    (each line encloses a further 5 % of events), events outside the 98 % line drawn as dots."""
    H, xe, ye = np.histogram2d(x, y, bins=nbins, range=[xr, yr])
    Hs = gaussian_filter(H, sigma)
    flat = np.sort(Hs.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    probs = np.r_[np.arange(step, 1.0 - outer + 1e-9, step), 1.0 - outer]
    levels = np.unique([flat[min(np.searchsorted(cum, p), len(flat) - 1)] for p in probs])
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    ax.contour(xc, yc, Hs.T, levels=levels, colors=[color], linewidths=0.4)
    ix = np.clip(np.digitize(x, xe) - 1, 0, nbins - 1)
    iy = np.clip(np.digitize(y, ye) - 1, 0, nbins - 1)
    out = Hs[ix, iy] < levels[0]
    ax.scatter(x[out], y[out], s=0.6, color=color, linewidths=0, rasterized=True)


BOX = dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.8)


plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "xtick.direction": "out", "ytick.direction": "out", "pdf.fonttype": 42,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
lo, hi = L([-400])[0], 1.0
tick_p, tick_l = L([0, 1e3, 1e4, 1e5]), ["0", "10$^3$", "10$^4$", "10$^5$"]
fig = plt.figure(figsize=(6.3, 5.6))
gs = GridSpec(5, 5, figure=fig, height_ratios=[1, 1, 0.28, 1, 1], hspace=0.12, wspace=0.12,
              left=0.11, right=0.99, top=0.95, bottom=0.08)
axes = {}
for panel, r0 in (("a", 0), ("b", 3)):
    for ri, (line, fns) in enumerate(LAYOUT.items()):
        for ci, fn in enumerate(fns):
            ax = fig.add_subplot(gs[r0 + ri, ci])
            axes[(panel, ri, ci)] = ax
            df, masks = gate_sample(fn)
            st = stats(fn)
            sc_key = [k for k in masks if k.endswith("Single Cells/Single Cells")][0]
            live_key = [k for k in masks if k.endswith("/LIVE")][0]
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_linewidth(0.6)
            if panel == "a":
                m = masks[sc_key]
                contour_outliers(ax, L(df["Comp-NIR-A"].values[m]), L(df["Comp-FITC-A"].values[m]), (lo, hi), (lo, hi),
                                 LINE_COL[line])
                ax.axvline(L([st["nir_max"]])[0], color="black", lw=0.8, ls="--")
                ax.text(0.97, 0.95, f"Live\n{st['pct_live']:.1f}%", transform=ax.transAxes, ha="right", va="top",
                        fontsize=7, bbox=BOX, zorder=5)
                ax.set_ylim(lo, hi)
                ax.set_yticks(tick_p)
                ax.set_yticklabels(tick_l if ci == 0 else [])
            else:
                m = masks[live_key]
                contour_outliers(ax, L(df["Comp-FITC-A"].values[m]), df["SSC-A"].values[m] / 1e3, (lo, hi), (0, 225),
                                 LINE_COL[line])
                for p, c, g in samples[fn]:
                    if g["type"] == "PolygonGate" and g["dims"][0][0] == "Comp-FITC-A":
                        v = np.array(g["verts"])
                        vx, vy = L(v[:, 0]), v[:, 1] / 1e3
                        ax.plot(np.r_[vx, vx[0]], np.r_[vy, vy[0]], color="black", lw=0.7)
                ax.text(0.03, 0.97, f"MHC-I$^-$\n{st['pct_neg']:.1f}%", transform=ax.transAxes, ha="left", va="top",
                        fontsize=7, bbox=BOX, zorder=5)
                ax.text(0.97, 0.97, f"MHC-I$^+$\n{st['pct_pos']:.1f}%", transform=ax.transAxes, ha="right", va="top",
                        fontsize=7, bbox=BOX, zorder=5)
                ax.set_ylim(0, 225)
                ax.set_yticks([0, 100, 200])
                if ci != 0:
                    ax.set_yticklabels([])
            ax.set_xlim(lo, hi)
            ax.set_xticks(tick_p)
            ax.set_xticklabels(tick_l if ri == 1 else [])
            ax.tick_params(length=2, pad=1.5)
            if ri == 0:
                ax.set_title(COLS[ci], pad=3)
            if ci == 0:
                ax.text(-0.62, 0.5, line, transform=ax.transAxes, rotation=90, ha="center", va="center", fontsize=8,
                        fontweight="bold", color=LINE_COL[line])
for panel, xl, yl in (("a", "Viability dye (LD-NIR)", "MHC-I (FITC)"), ("b", "MHC-I (FITC)", "SSC-A (×10$^3$)")):
    b0, b4, bt = axes[(panel, 1, 0)].get_position(), axes[(panel, 1, 4)].get_position(), axes[(panel, 0, 0)].get_position()
    fig.text((b0.x0 + b4.x1) / 2, b0.y0 - 0.045, xl, ha="center", va="top", fontsize=8)
    fig.text(0.045, (b0.y0 + bt.y1) / 2, yl, rotation=90, ha="center", va="center", fontsize=8)
    fig.text(0.005, bt.y1 + 0.035, panel, fontsize=9, fontweight="bold", va="bottom")
fig.savefig(OUT)
print("saved", OUT)
