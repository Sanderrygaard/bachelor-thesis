"""scFv CAR Jurkat tetramer staining figure, redrawn from raw FCS files and the FlowJo workspace.

Usage: python scfv_tetramer_figure.py path/to/181126_CC18_ScFv_test [output.pdf]
Needs numpy, pandas, scipy, matplotlib, flowutils. Writes scfv_car_tetramer_staining.pdf next to this script
unless an output path is given. Drawn in the style of the intracellular-stain figures (stain_flow_figures.py):
FlowJo-style contours with outliers (equal-probability levels, 5 % per line) in one colour per CAR,
sized for 0.85 of the thesis text width (13.6 cm).
Gating (FlowAI > cells > single cells > live > quadrants) is read from 24-Nov-2026.wsp;
quadrant percentages printed on the plots are FlowJo's own gate counts (% of live cells).
"""
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import flowutils.transforms as FT
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.path import Path as MPath
from scipy.ndimage import gaussian_filter

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name("scfv_car_tetramer_staining.pdf")
AI = {"GP100_Tet_A1_A01.fcs": "GP100_Tet_A1_A01.flowAI.2OXQ.csv", "GP100_Tet_A2_A02.fcs": "GP100_Tet_A2_A02.flowAI.T7VR.csv",
      "PRAME_Tet_B1_B01.fcs": "PRAME_Tet_B1_B01.flowAI.1D4U.csv", "PRAME_Tet_B2_B02.fcs": "PRAME_Tet_B2_B02.flowAI.6ST6.csv",
      "NY-ESO-1_tet_C1_C01.fcs": "NY-ESO-1_tet_C1_C01.flowAI.2YFG.csv", "NY-ESO-1_tet_C2_C02.fcs": "NY-ESO-1_tet_C2_C02.flowAI.HDC3.csv",
      "GP100_Tet_A11_A11.fcs": "GP100_Tet_A11_A11.flowAI.8M34.csv", "PRAME_Tet_B11_B11.fcs": "PRAME_Tet_B11_B11.flowAI.1X55.csv",
      "NY-ESO-1_tet_C11_C11.fcs": "NY-ESO-1_tet_C11_C11.flowAI.9GGT.csv"}
GRID = {"PRAME scFv": ["GP100_Tet_A1_A01.fcs", "PRAME_Tet_B1_B01.fcs", "NY-ESO-1_tet_C1_C01.fcs"],
        "NY-ESO-1 scFv": ["GP100_Tet_A2_A02.fcs", "PRAME_Tet_B2_B02.fcs", "NY-ESO-1_tet_C2_C02.fcs"],
        "Untransduced": ["GP100_Tet_A11_A11.fcs", "PRAME_Tet_B11_B11.fcs", "NY-ESO-1_tet_C11_C11.fcs"]}
COLS = ["gp100 tetramer", "PRAME tetramer", "NY-ESO-1 tetramer"]
TR = {"Comp-PE-A": dict(t=262144, m=4.42, w=0.5), "Comp-BUV395-A": dict(t=65536, m=3.82, w=0.5),
      "Comp-NIR-A": dict(t=262144, m=4.5, w=1.0)}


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


def L(v, ch):
    p = TR[ch]
    return FT.logicle(np.asarray(v, float).reshape(-1, 1), [0], t=p["t"], m=p["m"], w=p["w"], a=0).ravel()


def disp(v, ch):
    return L(v, ch) if ch in TR else v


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


root = ET.parse(D / "24-Nov-2026.wsp").getroot()
mats, samples, ranges = {}, {}, {}
for m in root.iter():
    if strip(m.tag) == "spilloverMatrix":
        mats.setdefault(attr(m, "name"), {attr(sp, "parameter"): {attr(c, "parameter"): float(attr(c, "value"))
                                                                  for c in sp if strip(c.tag) == "coefficient"}
                                          for sp in m if strip(sp.tag) == "spillover"})
for s in root.iter():
    if strip(s.tag) != "Sample":
        continue
    fn = urllib.parse.unquote(attr([c for c in s if strip(c.tag) == "DataSet"][0], "uri")).split("/")[-1]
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
    # display range of each linear axis: FlowJo stores ellipse gates in 256 channels of this range
    ranges[fn] = {}
    for tr in [c for c in s if strip(c.tag) == "Transformations"]:
        for x in tr:
            par = [attr(e, "name") for e in x.iter() if strip(e.tag) == "parameter"]
            if strip(x.tag) == "linear" and par:
                ranges[fn][par[0]] = (float(attr(x, "minRange")), float(attr(x, "maxRange")))


def in_gate(df, g, rng=None):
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
    if g["type"] == "EllipsoidGate":  # FlowJo stores ellipses in 256 display channels of each axis's range
        sc = [(rng or {}).get(n, (0.0, 262144.0)) for n in d]
        xy = np.column_stack([(df[n].values - lo) / ((hi - lo) / 256.0) for n, (lo, hi) in zip(d, sc)])
        f, e = np.array(g["foci"]), np.array(g["edge"])
        return np.linalg.norm(xy - f[0], axis=1) + np.linalg.norm(xy - f[1], axis=1) <= np.linalg.norm(e[0] - e[1])


def live_events(fn):
    df = read_fcs(D / "96 Well - U bottom" / fn)
    M, ch = mats["Compensation-1"], ["NIR-A", "PE-A", "BUV395-A"]
    comp = df[ch].values @ np.linalg.inv(np.array([[M[a][b] for b in ch] for a in ch]))
    for i, c in enumerate(ch):
        df["Comp-" + c] = comp[:, i]
    df["FlowAI"] = pd.read_csv(D / "24-Nov-2026" / "FlowAI" / AI[fn])["FlowAI"].values
    masks = {}
    for path, _, g in samples[fn]:
        parent = "/".join(path.split("/")[:-1])
        masks[path] = (masks[parent] if parent else np.ones(len(df), bool)) & in_gate(df, g, ranges[fn])
    return df[masks[[k for k in masks if k.endswith("/LIVE")][0]]]


# One colour per CAR; none of them is a cell-line colour of the stain figures (FM3 #0072B2, FM93/2 #B97A00, A375 #00795A).
ROW_COL = {"PRAME scFv": "#B2182B", "NY-ESO-1 scFv": "#6A3D9A", "Untransduced": "#4D4D4D"}
ROW_LABEL = {"PRAME scFv": "PRAME\nscFv CAR", "NY-ESO-1 scFv": "NY-ESO-1\nscFv CAR", "Untransduced": "Untransduced"}
BOX = dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.8)


def contour_outliers(ax, x, y, xr, yr, color, nbins=180, sigma=2.0, step=0.05, outer=0.02, lw=0.45):
    """FlowJo-style 'contour with outliers': equal-probability contours on the display scale
    (each line encloses a further 5 % of events), events outside the 98 % line as dots."""
    H, xe, ye = np.histogram2d(x, y, bins=nbins, range=[xr, yr])
    Hs = gaussian_filter(H, sigma)
    flat = np.sort(Hs.ravel())[::-1]
    cum = np.cumsum(flat) / flat.sum()
    probs = np.r_[np.arange(step, 1.0 - outer + 1e-9, step), 1.0 - outer]
    levels = np.unique([flat[min(np.searchsorted(cum, p), len(flat) - 1)] for p in probs])
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    ax.contour(xc, yc, Hs.T, levels=levels, colors=[color], linewidths=lw)
    ix = np.clip(np.digitize(x, xe) - 1, 0, nbins - 1)
    iy = np.clip(np.digitize(y, ye) - 1, 0, nbins - 1)
    out = Hs[ix, iy] < levels[0]
    ax.scatter(x[out], y[out], s=0.6, color=color, linewidths=0, rasterized=True)


def boxed(ax):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
    ax.tick_params(length=2, pad=1.5)


def log_ticks(ch, cand, lo, hi):
    """Ticks at the given raw values on the channel's logicle scale; a tick that would sit on the spine is skipped."""
    vals = [(L([v], ch)[0], lab) for v, lab in cand]
    vals = [(t, lab) for t, lab in vals if lo + 0.04 <= t <= hi]
    return [t for t, _ in vals], [lab for _, lab in vals]


plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8,
                     "axes.labelsize": 8, "axes.titlesize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "xtick.direction": "out",
                     "ytick.direction": "out", "pdf.fonttype": 42, "ps.fonttype": 42,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
PE, NG = "Comp-PE-A", "Comp-BUV395-A"
# y: 0.09 below -150 leaves room under the tNGFR- cells for the quadrant numbers; 1.04 holds the brightest event (1.023)
xlim, ylim = (L([-300], PE)[0], 1.0), (L([-150], NG)[0] - 0.09, 1.04)
XT = log_ticks(PE, [(0, "0"), (1e2, ""), (1e3, "10$^3$"), (1e4, ""), (1e5, "10$^5$")], *xlim)
YT = log_ticks(NG, [(0, "0"), (1e2, ""), (1e3, "10$^3$"), (1e4, "10$^4$")], *ylim)   # 0 and 10^2 sit too close to label both
QPOS = {"Q1": (0.03, 0.97, "left", "top"), "Q2": (0.97, 0.97, "right", "top"),
        "Q3": (0.97, 0.03, "right", "bottom"), "Q4": (0.03, 0.03, "left", "bottom")}

# Methods: scfv_car_tetramer_staining.pdf
# 1. Jurkat cells transduced with the PRAME or the NY-ESO-1 scFv CAR, and untransduced Jurkat cells, stained with gp100, PRAME or NY-ESO-1 pMHC tetramer (PE) and anti-tNGFR (BUV395); one well each.
# 2. Compensated with the workspace matrix; gated with the FlowAI, cells, single-cell and live gates of 24-Nov-2026.wsp.
# 3. Tetramer against tNGFR on logicle scales, as equal-probability contours (5 % per line) of all live single cells, outliers as dots; one colour per CAR.
# 4. Lines: the quadrant gate set in FlowJo, the same in every panel; numbers: FlowJo's quadrant counts as % of live cells.
fig, axs = plt.subplots(3, 3, figsize=(5.15, 4.95), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.07, hspace=0.1))
gates = set()
for ri, (row, fns) in enumerate(GRID.items()):
    for ci, fn in enumerate(fns):
        ax = axs[ri, ci]
        live = live_events(fn)
        contour_outliers(ax, L(live[PE].values, PE), L(live[NG].values, NG), xlim, ylim, ROW_COL[row])
        pops = samples[fn]
        n_live = [c for p, c, g in pops if p.endswith("/LIVE")][0]
        q = {p.split("/")[-1][:2]: (c, g) for p, c, g in pops if p.split("/")[-1].startswith("Q")}
        g2 = q["Q2"][1]
        gx, gy = float(g2["dims"][0][1]), float(g2["dims"][1][1])
        gates.add((gx, gy))
        ax.axvline(L([gx], PE)[0], color="black", lw=0.7)
        ax.axhline(L([gy], NG)[0], color="black", lw=0.7)
        for k, (tx, ty, ha, va) in QPOS.items():
            ax.text(tx, ty, f"{100 * q[k][0] / n_live:.1f}", transform=ax.transAxes, ha=ha, va=va,
                    fontsize=7, bbox=BOX, zorder=5)
        boxed(ax)
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_xticks(XT[0])
        ax.set_xticklabels(XT[1])
        ax.set_yticks(YT[0])
        ax.set_yticklabels(YT[1])
        if ri == 0:
            ax.set_title(COLS[ci], pad=3, fontweight="bold", loc="center")
        if ci == 2:
            ax.text(1.06, 0.5, ROW_LABEL[row], transform=ax.transAxes, rotation=270, ha="left", va="center",
                    fontsize=8, fontweight="bold", linespacing=1.1, color=ROW_COL[row])
assert len(gates) == 1, f"quadrant gates differ between samples: {gates}"
axs[1, 0].set_ylabel("tNGFR (BUV395)")
axs[2, 1].set_xlabel("Tetramer (PE)")
fig.savefig(OUT)
print("saved", OUT)
