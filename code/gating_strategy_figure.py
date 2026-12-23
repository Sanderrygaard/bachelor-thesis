"""Gating strategy of the flow cytometry assays, redrawn from raw FCS files and the FlowJo workspaces.

Usage:  python gating_strategy_figure.py [DATA_FOLDER] [OUT_FOLDER]
Defaults: DATA_FOLDER = ../DATA next to this script's folder, OUT_FOLDER = this script's folder.
Writes: gating_strategy.pdf
Needs numpy, pandas, scipy, matplotlib, flowutils.

One representative sample per assay. All gates and percentages are FlowJo's own (gate definitions and
event counts read from each workspace); FlowAI-cleaned events are used where the workspace has a FlowAI step.
Helper functions are copied from stain_flow_figures.py.
"""
import sys
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

import flowutils.transforms as FT
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.path import Path as MPath
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "DATA"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE

COL = {"FM3": "#0072B2", "FM93/2": "#B97A00", "A375": "#00795A"}
GREY = "#A6A6A6"
BOX = dict(boxstyle="square,pad=0.12", fc="white", ec="none", alpha=0.8)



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


def parse_gate(pop):
    gs = [c for c in pop if strip(c.tag) == "Gate"]
    if not gs:
        return None
    ge = list(gs[0])[0]
    out = {"type": strip(ge.tag), "dims": []}
    for d in ge:
        if strip(d.tag) == "dimension":
            nm = [attr(x, "name") for x in d if strip(x.tag) == "fcs-dimension"][0]
            out["dims"].append((nm, attr(d, "min"), attr(d, "max")))
    if out["type"] == "PolygonGate":
        out["verts"] = [[float(attr(c, "value")) for c in v] for v in ge if strip(v.tag) == "vertex"]
    if out["type"] == "EllipsoidGate":
        out["foci"] = [[float(attr(c, "value")) for c in v] for v in [e for e in ge if strip(e.tag) == "foci"][0]]
        out["edge"] = [[float(attr(c, "value")) for c in v] for v in [e for e in ge if strip(e.tag) == "edge"][0]]
    return out


class Workspace:
    """Spillover matrices, each sample's matrix name and its gate tree."""
    def __init__(self, wsp):
        root = ET.parse(wsp).getroot()
        self.mats, self.samples, self.comp_of = {}, {}, {}
        for m in root.iter():
            if strip(m.tag) == "spilloverMatrix" and attr(m, "name"):
                self.mats.setdefault(attr(m, "name"), {attr(sp, "parameter"): {
                    attr(c, "parameter"): float(attr(c, "value")) for c in sp if strip(c.tag) == "coefficient"}
                    for sp in m if strip(sp.tag) == "spillover"})
        for s in root.iter():
            if strip(s.tag) != "Sample":
                continue
            ds = [c for c in s if strip(c.tag) == "DataSet"]
            if not ds:
                continue
            fn = urllib.parse.unquote(attr(ds[0], "uri")).split("/")[-1]
            sm = [c for c in s if strip(c.tag) == "spilloverMatrix"]
            self.comp_of[fn] = attr(sm[0], "name") if sm else None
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
            self.samples[fn] = pops

    def singlets(self, path, ai=None):
        """Compensated single cells of one FCS file, gated with the workspace's scatter gates and,
        when its FlowAI file 'ai' is given, with the workspace's FlowAI gate as well."""
        fn = path.name
        df = read_fcs(path)
        if ai is not None:
            df["FlowAI"] = pd.read_csv(ai)["FlowAI"].values
        M = self.mats[self.comp_of[fn]]
        ch = [c for c in M if c in df.columns]
        comp = df[ch].values @ np.linalg.inv(np.array([[M[a][b] for b in ch] for a in ch]))
        for i, c in enumerate(ch):
            df["Comp-" + c] = comp[:, i]
        masks = {}
        for p, _, g in self.samples[fn]:
            if g is None:
                continue
            dims = [d[0] for d in g["dims"]]
            if any("Comp-" in d or d in ch for d in dims) or ("FlowAI" in dims and ai is None):
                continue
            if ai is None:
                p = p.replace("FlowAIGoodEvents/", "")
            parent = "/".join(p.split("/")[:-1])
            masks[p] = (masks[parent] if parent else np.ones(len(df), bool)) & in_gate(df, g)
        key = [k for k in masks if k.lower().endswith("single cells/single cells")][0]
        return df[masks[key]]

    def quadrants(self, fn, ab_key):
        """The sample's own FlowJo quadrant gates on antibody (channel name containing ab_key) against
        mCherry, directly below single cells: both thresholds and each quadrant's % of single cells
        (FlowJo's counts). Keys: antibody sign + mCherry sign, e.g. '+-' = antibody+ mCherry-."""
        pops = self.samples[fn]
        sp, sn = [(p, n) for p, n, g in pops if p.lower().endswith("single cells/single cells")][0]
        ab_thr = mc_thr = None
        pct = {}
        for p, n, g in pops:
            if g is None or g["type"] != "RectangleGate" or "/".join(p.split("/")[:-1]) != sp:
                continue
            d = {x[0]: (x[1], x[2]) for x in g["dims"]}
            a = [k for k in d if ab_key in k]
            m = [k for k in d if "PE-CF594" in k]
            if not a or not m:
                continue
            (alo, ahi), (mlo, mhi) = d[a[0]], d[m[0]]
            ab_thr, mc_thr = float(alo or ahi), float(mlo or mhi)
            pct[("+" if alo else "-") + ("+" if mlo else "-")] = 100 * n / sn
        return ab_thr, mc_thr, pct, sn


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
        return MPath(np.array(g["verts"])).contains_points(np.c_[df[d[0]].values, df[d[1]].values])
    if g["type"] == "EllipsoidGate":   # FlowJo stores ellipses in 256-channel display units of each axis's range
        (x0, sx), (y0, sy) = g.get("scale", ((0.0, 1024.0), (0.0, 1024.0)))
        xy = np.c_[(df[d[0]].values - x0) / sx, (df[d[1]].values - y0) / sy]
        f, e = np.array(g["foci"]), np.array(g["edge"])
        return np.linalg.norm(xy - f[0], axis=1) + np.linalg.norm(xy - f[1], axis=1) <= np.linalg.norm(e[0] - e[1])
    raise ValueError(g["type"])


def L(v):
    """Logicle display approximating FlowJo's biexponential scale (T 262144, M 4.42, W 0.5)."""
    return FT.logicle(np.asarray(v, float).reshape(-1, 1), [0], t=262144, m=4.42, w=0.5, a=0).ravel()


XLO, XHI = L([-600])[0], 1.0
TICKS, TICKL = L([0, 1e3, 1e4, 1e5]), ["0", "10$^3$", "10$^4$", "10$^5$"]


def contour_outliers(ax, x, y, xr, yr, color, nbins=180, sigma=2.0, step=0.05, outer=0.02, lw=0.45, dots=True):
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
    if dots:
        ix = np.clip(np.digitize(x, xe) - 1, 0, nbins - 1)
        iy = np.clip(np.digitize(y, ye) - 1, 0, nbins - 1)
        out = Hs[ix, iy] < levels[0]
        ax.scatter(x[out], y[out], s=0.6, color=color, linewidths=0, rasterized=True)


def boxed(ax):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)
    ax.tick_params(length=2, pad=1.5)


plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8,
                     "axes.labelsize": 8, "axes.titlesize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "legend.frameon": False, "xtick.direction": "out",
                     "ytick.direction": "out", "pdf.fonttype": 42, "ps.fonttype": 42,
                     "savefig.dpi": 400, "savefig.bbox": "tight"})
summary = []


YLO_M = L([-1500])[0]
QPOS = {"-+": (0.03, 0.97, "left", "top"), "++": (0.97, 0.97, "right", "top"),
        "--": (0.03, 0.03, "left", "bottom"), "+-": (0.97, 0.03, "right", "bottom")}
QUAD_COLS = {"-+": "pct_ab_neg_mcherry_pos", "++": "pct_ab_pos_mcherry_pos",
             "--": "pct_ab_neg_mcherry_neg", "+-": "pct_ab_pos_mcherry_neg"}


TICK_CAND = [(0, "0"), (1e2, ""), (1e3, "10$^3$"), (1e4, ""), (1e5, "10$^5$")]


def log_ticks(lo, hi):
    vals = [(L([v])[0], lab) for v, lab in TICK_CAND]
    vals = [(t, lab) for t, lab in vals if lo + 0.04 <= t <= hi]   # skip a tick that would sit on the spine
    return [t for t, _ in vals], [lab for _, lab in vals]




# --------------------------------------------------------------------------- gating strategy
ASSAYS = [  # label, workspace, FCS folder, representative sample, sample description
    ("Intracellular stain, KO round 1", DATA / "Flow_jo_intra_stain_05-Nov-2026.wsp", DATA / "041026_CC17_Intra_stain",
     "FM3 WT_D1_D01.fcs", "FM3 WT, anti-GP100"),
    ("Antibody titration", DATA / "111126_CC17_intra_titer" / "16-Nov-2026_DATABEHANDLING.wsp", DATA / "111126_CC17_intra_titer",
     "SAMPLES_C1_C01.fcs", "FM3 WT, anti-GP100"),
    ("NY-ESO-1 stain, KO round 2", DATA / "271126_NY-eso-ko-save" / "27-Nov-NY-ESO-STAIN.wsp", DATA / "271126_NY-eso-ko-save",
     "Specimen_001_FM93,2f,2 WT.fcs", "FM93/2 WT, anti-NY-ESO-1"),
    ("HLA class I stain, $\\beta_2$m KO", DATA / "181126_CC17_B2M_KO_stain" / "19-Nov-2026.wsp", DATA / "181126_CC17_B2M_KO_stain",
     "Samples_A1_A01.fcs", "FM3 electroporated"),
    ("Tetramer stain, scFv CAR Jurkat cells", DATA / "181126_CC18_ScFv_test" / "24-Nov-2026.wsp", DATA / "181126_CC18_ScFv_test",
     "PRAME_Tet_B1_B01.fcs", "PRAME scFv CAR, PRAME tetramer"),
]
COLS = ["Cells", "Single cells (FSC)", "Single cells (SSC)", "Live cells"]
DOT = "#4D4D4D"
GATE = "#C0392B"


def find(folder, name):
    hits = [p for p in folder.rglob(name) if p.is_file()]
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


def flowai_file(folder, fn):
    hits = sorted(folder.rglob(fn[:-4].replace(" ", "_") + ".flowAI.*.csv"))
    return hits[0] if hits else None


def compensated(W, path, ai):
    df = read_fcs(path)
    if ai is not None:
        df["FlowAI"] = pd.read_csv(ai)["FlowAI"].values
    M = W.mats[W.comp_of[path.name]]
    ch = [c for c in M if c in df.columns]
    comp = df[ch].values @ np.linalg.inv(np.array([[M[a][b] for b in ch] for a in ch]))
    for i, c in enumerate(ch):
        df["Comp-" + c] = comp[:, i]
    return df


def linear_ranges(wsp, fn):
    """minRange and maxRange of each linear display axis of one sample in a FlowJo workspace."""
    out = {}
    for s in ET.parse(wsp).getroot().iter():
        if strip(s.tag) != "Sample":
            continue
        ds = [c for c in s if strip(c.tag) == "DataSet"]
        if not ds or urllib.parse.unquote(attr(ds[0], "uri")).split("/")[-1] != fn:
            continue
        for tr in [c for c in s if strip(c.tag) == "Transformations"]:
            for x in tr:
                par = [attr(e, "name") for e in x.iter() if strip(e.tag) == "parameter"]
                if strip(x.tag) == "linear" and par:
                    out[par[0]] = (float(attr(x, "minRange")), float(attr(x, "maxRange")))
    return out


def with_scale(g, rng):
    """Ellipse gate with the display-to-data scale of its two axes (256 display channels per axis range)."""
    if g is None or g["type"] != "EllipsoidGate":
        return g
    sc = []
    for d in g["dims"]:
        lo, hi = rng.get(d[0], (0.0, 262144.0))
        sc.append((lo, (hi - lo) / 256.0))
    return dict(g, scale=tuple(sc))


def gate_steps(W, fn, df, has_ai, rng):
    """The workspace's gate chain down to live (or single) cells: list of (step, gate, parent mask, own mask, %)."""
    pops = {p: (n, with_scale(g, rng)) for p, n, g in W.samples[fn]}
    root = "FlowAIGoodEvents" if has_ai and "FlowAIGoodEvents" in pops else None
    mask = in_gate(df, pops[root][1]) if root else np.ones(len(df), bool)
    n_parent = pops[root][0] if root else len(df)
    path, steps = root, []

    def child(test):
        kids = [p for p in pops if "/".join(p.split("/")[:-1]) == (path or "") and pops[p][1] is not None and test(pops[p][1])]
        return kids[0] if kids else None
    tests = [lambda g: g["type"] == "EllipsoidGate",
             lambda g: g["type"] == "PolygonGate" and {d[0] for d in g["dims"]} == {"FSC-W", "FSC-H"},
             lambda g: g["type"] == "PolygonGate" and {d[0] for d in g["dims"]} == {"SSC-W", "SSC-H"},
             lambda g: g["type"] == "RectangleGate" and "Comp-NIR-A" in [d[0] for d in g["dims"]]]
    for name, test in zip(COLS, tests):
        p = child(test)
        if p is None:
            steps.append((name, None, mask, None, None))
            continue
        n, g = pops[p]
        own = mask & in_gate(df, g)
        steps.append((name, g, mask, own, 100 * n / n_parent))
        mask, n_parent, path = own, n, p
    return steps, (100 * pops[root][0] / len(df) if root else None)


def ellipse_xy(g):
    f, e = np.array(g["foci"]), np.array(g["edge"])
    a = np.linalg.norm(e[0] - e[1]) / 2
    c = (f[0] + f[1]) / 2
    cd = np.linalg.norm(f[1] - f[0]) / 2
    b = np.sqrt(max(a * a - cd * cd, 0))
    th = np.arctan2(*(f[1] - f[0])[::-1])
    t = np.linspace(0, 2 * np.pi, 200)
    x, y = a * np.cos(t), b * np.sin(t)
    (x0, sx), (y0, sy) = g.get("scale", ((0.0, 1024.0), (0.0, 1024.0)))
    return x0 + sx * (c[0] + x * np.cos(th) - y * np.sin(th)), y0 + sy * (c[1] + x * np.sin(th) + y * np.cos(th))


def scatter_lim(v, gate_v=()):
    hi = max(np.percentile(v, 99.5), *(list(gate_v) or [0]))
    return 0, min(262144, hi * 1.08)


def k_ticks(ax, axis, hi):
    step = 100e3 if hi > 200e3 else (50e3 if hi > 100e3 else 25e3)
    t = np.arange(0, hi + 1, step)
    (ax.set_xticks if axis == "x" else ax.set_yticks)(t)
    (ax.set_xticklabels if axis == "x" else ax.set_yticklabels)([f"{v / 1e3:.0f}" for v in t])


def panel(ax, step, df):
    name, g, parent, own, pct = step
    boxed(ax)
    if g is None:
        ax.set_xticks([]); ax.set_yticks([])
        ax.text(0.5, 0.5, "No viability dye\n(fixed cells)", transform=ax.transAxes, ha="center", va="center",
                fontsize=7, color="#6B6B6B")
        return
    d = df[parent]
    if g["type"] == "EllipsoidGate":
        xs, ys = "FSC-A", "SSC-A"
        gx, gy = ellipse_xy(g)
        xl, yl = scatter_lim(d[xs].values, gx), scatter_lim(d[ys].values, gy)
        contour_outliers(ax, d[xs].values, d[ys].values, xl, yl, DOT, lw=0.4)
        ax.plot(gx, gy, color=GATE, lw=0.9)
        k_ticks(ax, "x", xl[1]); k_ticks(ax, "y", yl[1])
        ax.set_xlabel("FSC-A ($\\times10^3$)", labelpad=1); ax.set_ylabel("SSC-A ($\\times10^3$)", labelpad=1)
    elif g["type"] == "PolygonGate":
        dims = [x[0] for x in g["dims"]]
        kind = dims[0][:3]
        xs, ys = kind + "-H", kind + "-W"
        v = np.array(g["verts"])
        if dims[0] != xs:
            v = v[:, ::-1]
        v = np.vstack([v, v[:1]])
        xl, yl = scatter_lim(d[xs].values, v[:, 0]), scatter_lim(d[ys].values, v[:, 1])
        contour_outliers(ax, d[xs].values, d[ys].values, xl, yl, DOT, lw=0.4)
        ax.plot(v[:, 0], v[:, 1], color=GATE, lw=0.9)
        k_ticks(ax, "x", xl[1]); k_ticks(ax, "y", yl[1])
        ax.set_xlabel(f"{xs} ($\\times10^3$)", labelpad=1); ax.set_ylabel(f"{ys} ($\\times10^3$)", labelpad=1)
    else:  # live gate: Comp-NIR-A below a threshold
        lims = {x[0]: (x[1], x[2]) for x in g["dims"]}
        hi = float(lims["Comp-NIR-A"][1])
        x = L(d["Comp-NIR-A"].values)
        yl = scatter_lim(d["SSC-A"].values)
        contour_outliers(ax, x, d["SSC-A"].values, (XLO, XHI), yl, DOT, lw=0.4)
        ax.axvline(L([hi])[0], color=GATE, lw=0.9)
        t, lab = log_ticks(XLO, XHI)
        ax.set_xticks(t); ax.set_xticklabels(lab); ax.set_xlim(XLO, XHI)
        k_ticks(ax, "y", yl[1])
        ax.set_xlabel("Viability dye (NIR)", labelpad=1); ax.set_ylabel("SSC-A ($\\times10^3$)", labelpad=1)
    ax.text(0.04, 0.96, f"{pct:.1f} %", transform=ax.transAxes, ha="left", va="top", fontsize=7, color=GATE, bbox=BOX)


# Methods:
# 1. One representative sample of each flow cytometry assay (named in the row labels), read from its raw FCS file.
# 2. Each sample is compensated with its FlowJo workspace's spillover matrix; where the workspace has a FlowAI step, only FlowAI-retained events are plotted.
# 3. Each column shows the parent population of the next gate: cells (ellipse on FSC-A/SSC-A), single cells on FSC-H/FSC-W, single cells on SSC-H/SSC-W and, where a viability dye was used, live cells (NIR below FlowJo's threshold).
# 4. Gates (red) are the workspace's own gate definitions; numbers are FlowJo's event counts as % of the parent population.
# 5. Equal-probability contours (5 % per line) with outlying events as dots; scatter axes linear, NIR on a logicle scale.
fig, axes = plt.subplots(len(ASSAYS), 4, figsize=(6.3, 7.4), gridspec_kw=dict(wspace=0.68, hspace=0.95))
for r, (label, wsp, folder, fn, desc) in enumerate(ASSAYS):
    W = Workspace(wsp)
    path = find(folder, fn)
    ai = flowai_file(folder, fn)
    df = compensated(W, path, ai)
    steps, ai_pct = gate_steps(W, fn, df, ai is not None, linear_ranges(wsp, fn))
    print(f"{label}: {fn}, events {len(df)}, FlowAI kept {ai_pct if ai_pct is None else round(ai_pct, 1)} %,",
          ", ".join(f"{s[0]} {s[4]:.1f} % (recomputed {100 * s[3].sum() / s[2].sum():.1f} %)" for s in steps if s[4] is not None))
    for c, st in enumerate(steps):
        panel(axes[r, c], st, df)
    pos = axes[r, 0].get_position()
    fig.text(pos.x0 - 0.075, pos.y1 + 0.012, f"$\\bf{{{chr(97 + r)}}}$  {label}: {desc}", ha="left", va="bottom", fontsize=8)
for c, name in enumerate(COLS):
    axes[0, c].set_title(name, fontsize=8, pad=17)
fig.savefig(OUT / "gating_strategy.pdf")
plt.close(fig)
print("wrote", OUT / "gating_strategy.pdf")
