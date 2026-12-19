"""
One ice-thickness field (from the SSA run) with the grounding lines
(groundedmask = 0) of SSA, Blatter-Pattyn and Full-Stokes drawn on top in white,
all at the last time step.

The three grounding lines are all white, so they are told apart by line style
and width. Contours are computed on a finer regular grid (REFINE) interpolated
from each mesh, which gives much smoother lines than the raw mesh nodes.

Meshes are reduced to the LOWEST node of every (x, y) column, which handles
the 2D SSA mesh and the 3D BP / FS meshes (where groundedmask only exists on
the lower surface) in the same way.

Install once:  pip install pyvista matplotlib numpy
"""
import glob
import re
from pathlib import Path

import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import contourpy   # installed together with matplotlib

# ------------------------- EDIT THIS SECTION -------------------------
# The FIRST entry is the SSA run: its thickness is used as the background.
# "path" is either a .pvd file, or a glob pattern for the per-timestep
# files (.vtu or .pvtu). The last time step is picked automatically.
# FILL IN the paths (use the same experiment for all three).
MODELS = [
    {"label": "SSA",            "path": "", "ls": "-",  "lw": 1.0, "marker": "o"},
    {"label": "Blatter-Pattyn", "path": "",  "ls": "--", "lw": 1.0, "marker": "s"},
    {"label": "Full-Stokes",    "path": ""*.pvtu",  "ls": ":",  "lw": 1.2, "marker": "^"},
]
MARKER_SIZE = 4.5            # small markers
MARKER_SPACING = 0.025       # spacing between markers along a line (fraction of the axes size)
THICKNESS_NAME = "h"         # ice thickness array (e.g. "h" or "thickness"), case-insensitive
MASK_NAME = "groundedmask"   # case-insensitive
LEVEL = 0.0                  # grounding-line contour level
CMAP = "viridis"             # colormap for thickness
GL_COLOR = "white"
REFINE = 4                   # contour grid has ~REFINE x more points per axis than the mesh (try 2-8)
UNITS = 1e3                  # divide coordinates by this (1e3 -> km)
TITLE = "SSA ice thickness with grounding lines, final time step"
OUTFILE = "thickness_ssa_gl_all.png"
# ---------------------------------------------------------------------


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def load_last_step(path):
    """Return the mesh for the last time step of a run."""
    p = Path(path)
    if p.suffix.lower() == ".pvd":
        reader = pv.PVDReader(str(p))
        reader.set_active_time_point(len(reader.time_values) - 1)
        print(f"  {p.name}: last time = {reader.time_values[-1]}")
        mesh = reader.read()
    else:
        files = sorted(glob.glob(path), key=natural_key)
        if not files:
            raise FileNotFoundError(f"No files match: {path}")
        print(f"  using last file: {files[-1]}")
        mesh = pv.read(files[-1])
    if isinstance(mesh, pv.MultiBlock):
        mesh = mesh.combine()
    return mesh


def get_bottom_fields(mesh, names):
    """Return (x, y) and a dict of arrays, taken at the lowest node of every
    (x, y) column."""
    point_lookup = {k.lower(): k for k in mesh.point_data.keys()}
    if any(n.lower() not in point_lookup for n in names):
        mesh = mesh.cell_data_to_point_data()
        point_lookup = {k.lower(): k for k in mesh.point_data.keys()}
    for n in names:
        if n.lower() not in point_lookup:
            raise KeyError(f"'{n}' not found. Available: {list(mesh.point_data.keys())}")

    pts = mesh.points
    xy = np.round(pts[:, :2], 3)
    z = pts[:, 2]

    # sort by z so the first occurrence of each (x, y) is the lowest node
    order = np.argsort(z, kind="stable")
    _, first = np.unique(xy[order], axis=0, return_index=True)
    sel = order[first]

    fields = {n: np.asarray(mesh.point_data[point_lookup[n.lower()]]).ravel()[sel]
              for n in names}
    return pts[sel, :2], fields


def refined_mask(x, y, mask, xg, yg):
    """Interpolate the mask onto the fine grid (xg, yg) for smooth contours."""
    ok = np.isfinite(mask)
    tri = mtri.Triangulation(x[ok], y[ok])
    interp = mtri.LinearTriInterpolator(tri, mask[ok])
    return interp(xg, yg)          # masked array; outside the mesh is masked


# --- SSA: thickness background + its own mask ---
print(MODELS[0]["label"])
ssa_mesh = load_last_step(MODELS[0]["path"])
ssa_xy, ssa_f = get_bottom_fields(ssa_mesh, [THICKNESS_NAME, MASK_NAME])
sx, sy = ssa_xy[:, 0] / UNITS, ssa_xy[:, 1] / UNITS
h = ssa_f[THICKNESS_NAME]

# fine grid over the SSA domain, sized from the SSA node density
n_nodes = len(sx)
aspect = (sx.max() - sx.min()) / (sy.max() - sy.min())
ny = int(np.sqrt(n_nodes / aspect) * REFINE)
nx = int(ny * aspect)
xg, yg = np.meshgrid(np.linspace(sx.min(), sx.max(), nx),
                     np.linspace(sy.min(), sy.max(), ny))
print(f"Contour grid: {nx} x {ny}")


fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)

okh = np.isfinite(h)
im = ax.tripcolor(sx[okh], sy[okh], h[okh], shading="gouraud",
                  cmap=CMAP, zorder=0)

# Horizontal colour bar below the plot
cbar = fig.colorbar(im, ax=ax, orientation="horizontal",
                    pad=0.12, shrink=0.75, aspect=35)
cbar.set_label("Ice thickness, SSA (m)", fontsize=14, labelpad=8)
cbar.ax.tick_params(labelsize=12)

# --- grounding lines of all three models ---
handles = []
for i, m in enumerate(MODELS):
    if i == 0:
        x, y, mask = sx, sy, ssa_f[MASK_NAME]
    else:
        print(m["label"])
        mesh = load_last_step(m["path"])
        xy, f = get_bottom_fields(mesh, [MASK_NAME])
        x, y, mask = xy[:, 0] / UNITS, xy[:, 1] / UNITS, f[MASK_NAME]

    zg = refined_mask(x, y, mask, xg, yg)

    lines = contourpy.contour_generator(xg, yg, zg).lines(LEVEL)
    for seg in lines:
        ax.plot(seg[:, 0], seg[:, 1], color=GL_COLOR, ls=m["ls"],
                lw=m["lw"], marker=m["marker"], ms=MARKER_SIZE,
                markevery=MARKER_SPACING, zorder=3)

    handles.append(plt.Line2D([], [], color=GL_COLOR, ls=m["ls"],
                              lw=m["lw"], marker=m["marker"],
                              ms=MARKER_SIZE, label=m["label"]))

# Legend
ax.legend(handles=handles, loc="upper right", facecolor="0.15",
          edgecolor="none", labelcolor="white", framealpha=0.85,
          fontsize=12)

# Axis labels and tick numbers
ax.set_xlabel("x (km)", fontsize=15, labelpad=8)
ax.set_ylabel("y (km)", fontsize=15, labelpad=8)
ax.tick_params(axis="both", which="major", labelsize=13)

ax.set_aspect("equal")
ax.set_title(TITLE, fontsize=16, pad=12)

fig.savefig(OUTFILE, dpi=300, bbox_inches="tight")
plt.show()
