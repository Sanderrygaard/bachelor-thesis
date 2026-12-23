"""Pipeline schematic: how the PRAME and NY-ESO-1 scFv CARs were built and tested.

Usage: python scfv_car_pipeline.py [output.pdf]
Needs matplotlib. Writes scfv_car_pipeline.pdf next to this script unless an output path is given.
Drawn in the style of the thesis flow figures (DejaVu Sans, 8 pt titles, 7 pt text), at the full
text width (16 cm). Content follows the methods: scFv design, Golden Gate assembly, virus production,
transduction and titration, pMHC tetramers.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("scfv_car_pipeline.pdf")

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 8,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400, "savefig.bbox": "tight",
                     "savefig.pad_inches": 0.02})   # small margin: the file prints at the text width

INK, EDGE, BUILD_FILL, TEST_FILL = "#3A3A3A", "#8C8C8C", "#F0F0F0", "#FFFFFF"
W, LAB = 6.3, 0.26                       # figure width and left label column (inches)
GAP, BH = 0.17, 0.84                     # gap between boxes, box height
BW = (W - LAB - 3 * GAP) / 4             # box width
Y1 = 2.05                                # bottom of the build row
Y2 = Y1 - 0.34 - BH                      # bottom of the test row
HI = 0.52                                # height of the tetramer input box
YI = Y2 - 0.20 - HI                    # bottom of the tetramer input box
H = Y1 + BH + 0.04

BUILD = [("scFv design", "VH and VL of a PRAME\nand a NY-ESO-1 Fab,\njoined by a G4S linker"),
         ("Gene synthesis", "Codon-optimised gene\nfragments with BsmBI\nends (Twist)"),
         ("Golden Gate", "BsmBI assembly into\nthe CAR vector MB03;\nchecked by PCR and\nSanger sequencing"),
         ("Lentivirus", "MB03 and packaging\nplasmids in HEK 293T;\nharvest at 24 and 48 h,\nLenti-X concentration")]
TEST = [("Transduction", "Jurkat and TPR Jurkat;\nfive-fold virus series,\n1:50 to 1:156,250"),
        ("tNGFR readout", "Flow cytometry:\n% tNGFR⁺ live cells;\none dilution kept\nper culture"),
        ("Tetramer stain", "CAR and untransduced\nJurkat; gp100, PRAME\nand NY-ESO-1 tetramers\n(PE) + anti-tNGFR"),
        ("Specificity", "Flow cytometry:\ntetramer⁺ tNGFR⁺ cells;\nown target vs. the\ntwo other targets")]


def x0(col):
    return LAB + col * (BW + GAP)


def box(ax, col, y, num, title, body, fill, dashed=False, h=BH):
    p = FancyBboxPatch((x0(col), y), BW, h, boxstyle="round,pad=0,rounding_size=0.05",
                       fc=fill, ec=EDGE, lw=0.7, ls=(0, (3, 2)) if dashed else "-", zorder=1)
    ax.add_patch(p)
    tx = x0(col) + 0.09
    if num is not None:
        ax.add_patch(Circle((x0(col) + 0.13, y + h - 0.13), 0.085, fc=INK, ec="none", zorder=2))
        ax.text(x0(col) + 0.13, y + h - 0.13, str(num), color="white", fontsize=7, fontweight="bold",
                ha="center", va="center_baseline", zorder=3)
        tx = x0(col) + 0.27
    t = ax.text(tx, y + h - 0.13, title, fontsize=8, fontweight="bold", color=INK, ha="left",
                va="center_baseline", zorder=3)
    b = ax.text(x0(col) + 0.09, y + h - 0.27, body, fontsize=7, color=INK, ha="left", va="top",
                linespacing=1.25, zorder=3)
    return p, [t, b]


def arrow(ax, pts):
    """Arrow along a polyline of (x, y) points, head at the last point."""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=0.8, solid_capstyle="butt", zorder=0)
    ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle="-|>", mutation_scale=7, lw=0.8,
                                 color=INK, shrinkA=0, shrinkB=0.5, zorder=0))


fig = plt.figure(figsize=(W, H - YI + 0.04))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(YI - 0.04, H)
ax.axis("off")

# Methods: scfv_car_pipeline.pdf
# 1. Schematic, no data: the steps of building and testing the two scFv CARs as described in the methods
#    (scFv design, Golden Gate assembly, virus production, transduction and titration, pMHC tetramers).
# 2. Top row: construction; bottom row: tests in Jurkat cells; dashed box: the tetramers, an input to step 7.
boxes = []
for i, (title, body) in enumerate(BUILD):
    boxes.append(box(ax, i, Y1, i + 1, title, body, BUILD_FILL))
for i, (title, body) in enumerate(TEST):
    boxes.append(box(ax, i, Y2, i + 5, title, body, TEST_FILL))
boxes.append(box(ax, 2, YI, None, "pMHC tetramers", "Peptide-exchanged HLA\non streptavidin-PE",
                 TEST_FILL, dashed=True, h=HI))
# the input box has its title and text one line apart
boxes[-1][1][1].set_y(YI + HI - 0.25)

for y in (Y1, Y2):
    for col in range(3):
        arrow(ax, [(x0(col) + BW, y + BH / 2), (x0(col + 1), y + BH / 2)])
ym = (Y1 + Y2 + BH) / 2
arrow(ax, [(x0(3) + BW / 2, Y1), (x0(3) + BW / 2, ym), (x0(0) + BW / 2, ym), (x0(0) + BW / 2, Y2 + BH)])
arrow(ax, [(x0(2) + BW / 2, YI + HI), (x0(2) + BW / 2, Y2)])

for y, lab in ((Y1, "Construction"), (Y2, "Testing")):
    ax.text(LAB / 2 - 0.04, y + BH / 2, lab, rotation=90, ha="center", va="center", fontsize=8,
            fontweight="bold", color="#6B6B6B")

fig.savefig(OUT)
print("saved", OUT)
