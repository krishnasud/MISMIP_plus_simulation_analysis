"""
Combined panel figure: grounding line (groundedmask = 0) at the last time step.
One panel per viscosity condition. Each panel shows

    spinup (one line)  +  1r and 1ra from SSA, Blatter-Pattyn and Full-Stokes

over a light bedrock background.

  colour     -> model       (SSA / BP / FS)
  line style -> experiment  (spinup / 1r / 1ra)

Meshes are reduced to the LOWEST node of every (x, y) column, which handles the
2D SSA mesh and the 3D BP / FS meshes (groundedmask only exists on the lower
surface) in the same way. Only nodes near the plotted x-window are kept, so
plotting is much faster.

Install once:  pip install pyvista matplotlib numpy
"""
import glob
import re
from pathlib import Path

import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt

# ------------------------- EDIT THIS SECTION -------------------------
# Spinup is shared by every panel, so it is read once.
SPINUP_PATH = ""

# One entry per panel (viscosity condition). For each model: its 1r / 1ra runs.
# "path" is either a .pvd file, or a glob pattern for the per-timestep
# files (.vtu or .pvtu). The last time step is picked automatically.
PANELS = [
    {
        "title": "n=3, original stress",
        "SSA": [
          ##{"label": "1r",  "path": ""},
          ##{"label": "1ra", "path": ""},
        ],
        "BP": [
            {"label": "1r",  "path": ""},
            {"label": "1ra", "path": ""},
        ],
        "FS": [
            {"label": "1r",     "path": ""},
            ##{"label": "1ra",    "path": ""},
        ],
    },
    {
        "title": "n=4, original stress",
        "SSA": [
          ##{"label": "1r",  "path": ""},
          ##{"label": "1ra", "path": ""},
        ],
        "BP": [
            {"label": "1r",  "path": ""},
            {"label": "1ra", "path": ""},
        ],
        "FS": [
            {"label": "1r",     "path": ""},
            ##{"label": "1ra",    "path": ""},
        ],
    },
    {
        "title": "n=3, 10A",
        "SSA": [
          ##{"label": "1r",  "path": ""},
          ##{"label": "1ra", "path": ""},
        ],
        "BP": [
            {"label": "1r",  "path": ""},
            {"label": "1ra", "path": ""},
        ],
        "FS": [
            {"label": "1r",     "path": ""},
            ##{"label": "1ra",    "path": ""},
        ],
    },
    {
        "title": "n=4, 10A",
        "SSA": [
          ##{"label": "1r",  "path": ""},
          ##{"label": "1ra", "path": ""},
        ],
        "BP": [
            {"label": "1r",  "path": ""},
           ##"label": "1ra", "path": ""},
        ],
        "FS": [
            ##{"label": "1r",     "path": ""},
            ##{"label": "1ra",    "path": ""},
        ],
    },
]

# model colours and legend names (order = drawing / legend order)
MODELS = [
    ("SSA", "SSA",            "#1f77b4"),
    ("BP",  "Blatter-Pattyn", "#d62728"),
    ("FS",  "Full-Stokes",    "#2ca02c"),
]

# line style per experiment (spinup is drawn in SPINUP_COLOR)
EXPERIMENTS = {
    "spinup": {"ls": "-",  "lw": 2.4},
    "1r":     {"ls": "--", "lw": 1.8},
    "1ra":    {"ls": ":",  "lw": 2.4},
}
SPINUP_COLOR = "0.15"        # dark grey / near black

MASK_NAME = "groundedmask"   # matched case-insensitively
LEVEL = 0.0                  # contour level
BEDROCK_NAME = "bedrock"     # matched case-insensitively
BEDROCK_ALPHA = 0.35         # lower = lighter background
UNITS = 1e3                  # divide coordinates by this (1e3 -> km)

XLIM = (300, 600)            # x window in km (None = full domain)
YLIM = (0, 40)               # y window in km (None = full domain)
ASPECT = "auto"              # "auto" = fill each panel (stretches y); "equal" = true scale;
                             # a number such as 3 = one y-km is drawn 3x as long as one x-km
CROP_MARGIN = 20             # km of extra data kept outside the x/y window (speed-up)

LAYOUT = (2, 2)              # (rows, columns); use (4, 1) to stack the panels
FIGSIZE = (14, 8)
OUTFILE = "grounding_lines_panels_all_zoomed.png"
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


def get_bottom_field_xy(mesh, name):
    """Return x, y (in plot units, cropped to the x window) and the values of
    array `name` on the lowest node of every (x, y) column."""
    lookup = {k.lower(): k for k in mesh.point_data.keys()}
    if name.lower() not in lookup:
        cell_lookup = {k.lower(): k for k in mesh.cell_data.keys()}
        if name.lower() not in cell_lookup:
            raise KeyError(f"'{name}' not found. Available: {list(mesh.point_data.keys())}")
        mesh = mesh.cell_data_to_point_data()
        lookup = {k.lower(): k for k in mesh.point_data.keys()}
    vals = np.asarray(mesh.point_data[lookup[name.lower()]]).ravel()

    pts = mesh.points
    xy = np.round(pts[:, :2], 3)
    order = np.argsort(pts[:, 2], kind="stable")   # first occurrence = lowest node
    _, first = np.unique(xy[order], axis=0, return_index=True)
    sel = order[first]

    x, y, v = pts[sel, 0] / UNITS, pts[sel, 1] / UNITS, vals[sel]
    keep = np.isfinite(v)
    if XLIM is not None:
        keep &= (x >= XLIM[0] - CROP_MARGIN) & (x <= XLIM[1] + CROP_MARGIN)
    if YLIM is not None:
        keep &= (y >= YLIM[0] - CROP_MARGIN) & (y <= YLIM[1] + CROP_MARGIN)
    return x[keep], y[keep], v[keep]


_gl_cache = {}


def load_gl(path):
    """Grounding-line mask data for a run (cached by path)."""
    if path not in _gl_cache:
        _gl_cache[path] = get_bottom_field_xy(load_last_step(path), MASK_NAME)
    return _gl_cache[path]


def draw_gl(ax, data, color, style, zorder):
    x, y, v = data
    ax.tricontour(x, y, v, levels=[LEVEL], colors=[color],
                  linestyles=[style["ls"]], linewidths=[style["lw"]], zorder=zorder)


# --- spinup: read once; gives both the bedrock and the spinup grounding line ---
print("Spinup (bedrock + grounding line)")
spin_mesh = load_last_step(SPINUP_PATH)
bx, by, bvals = get_bottom_field_xy(spin_mesh, BEDROCK_NAME)
spin_gl = get_bottom_field_xy(spin_mesh, MASK_NAME)
del spin_mesh

rows, cols = LAYOUT
fig, axes = plt.subplots(rows, cols, figsize=FIGSIZE, sharex=True, sharey=True,
                         constrained_layout=True)

bed = None
for ax, panel in zip(np.atleast_1d(axes).ravel(), PANELS):
    print(f"\nPanel: {panel['title']}")

    ax.tripcolor(bx, by, bvals, shading="gouraud", cmap="Greys",
                 alpha=BEDROCK_ALPHA, zorder=0)
    bed = ax.collections[0]

    # one spinup line per panel
    draw_gl(ax, spin_gl, SPINUP_COLOR, EXPERIMENTS["spinup"], zorder=2)

    # 1r / 1ra for each model
    for key, _name, color in MODELS:
        for run in panel.get(key, []):
            print(f"{key} {run['label']}")
            draw_gl(ax, load_gl(run["path"]), color, EXPERIMENTS[run["label"]], zorder=3)

    ax.set_title(panel["title"])
    ax.set_aspect(ASPECT)

axes_flat = np.atleast_1d(axes).ravel()
if XLIM is not None:
    axes_flat[0].set_xlim(*XLIM)       # shared axes: applies to all panels
if YLIM is not None:
    axes_flat[0].set_ylim(*YLIM)

for ax in np.atleast_2d(axes)[-1, :]:
    ax.set_xlabel("x (km)")
for ax in np.atleast_2d(axes)[:, 0]:
    ax.set_ylabel("y (km)")

# one shared bedrock colorbar
cbar = fig.colorbar(bed, ax=axes_flat.tolist(), pad=0.02, shrink=0.8)
cbar.set_label("Bedrock elevation (m)")

# one shared legend: colours = models, line styles = experiments
handles = [plt.Line2D([], [], color=c, lw=2.4, label=name) for _k, name, c in MODELS]
handles += [plt.Line2D([], [], color=(SPINUP_COLOR if exp == "spinup" else "0.4"),
                       ls=st["ls"], lw=st["lw"], label=exp)
            for exp, st in EXPERIMENTS.items()]
fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)

fig.suptitle("Grounding line at final time step")
fig.savefig(OUTFILE, dpi=300)
plt.show()