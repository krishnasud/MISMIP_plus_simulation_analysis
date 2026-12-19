"""
Cross sections of the ice (upper surface + lower surface) over the bedrock, at the
last time step, for Blatter-Pattyn and Full-Stokes. One panel per viscosity
condition, with the spinup drawn once per panel. Use it to see the floating
shelf (base above the bed, below sea level) near the shear margins.

  colour     -> model       (BP / FS)
  line style -> experiment  (spinup / 1r / 1ra)
  each run is drawn as TWO lines of the same style: upper surface and base.

Geometry comes straight from the 3D mesh: the highest node of every (x, y) column
is the upper surface, the lowest node is the base. The section is then
interpolated along a straight line, so it does not depend on the mesh layout.

SECTION_AXIS = "x": slice at constant x (a cut ACROSS the flow, horizontal axis = y)
SECTION_AXIS = "y": slice at constant y (a cut ALONG the flow, horizontal axis = x)

Install once:  pip install pyvista matplotlib numpy
"""
import glob
import re
from pathlib import Path

import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.patches import Patch

# ------------------------- EDIT THIS SECTION -------------------------
# Spinup is shared by every panel, so it is read once. It is a 2D SSA file, so its
# surface / base are taken from the arrays ZS_NAME / ZB_NAME (skipped if missing);
# its bedrock is used as the bedrock in every panel.
SPINUP_PATH = ""

# One entry per panel (viscosity condition). "path" is either a .pvd file, or a glob
# pattern for the per-timestep files. The last time step is picked automatically.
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
    ("BP", "Blatter-Pattyn", "#d62728"),
    ("FS", "Full-Stokes",    "#2ca02c"),
]

# line style per experiment (spinup is drawn in SPINUP_COLOR)
EXPERIMENTS = {
    "spinup": {"ls": "-",  "lw": 1.8},
    "1r":     {"ls": "--", "lw": 1.5},
    "1ra":    {"ls": ":",  "lw": 2.0},
}
SPINUP_COLOR = "0.15"

# --- where to cut (all in km) ---
SECTION_AXIS = "x"           # "x": cut at constant x, across the flow (horizontal axis = y)
                             # "y": cut at constant y, along the flow (horizontal axis = x)
SECTION_AT = 425.0         # position of the cut in km, CHANGE this to a spot on the shelf
SECTION_RANGE = (0, 40)      # horizontal range of the plot in km (y for "x", x for "y")
BAND = 5.0                   # km of mesh kept on each side of the cut (speed-up)
ZLIM = None                  # vertical range in m, e.g. (-800, 300); None = automatic

BEDROCK_NAME = "bedrock"     # array names, matched case-insensitively
ZB_NAME = "zb"               # lower-surface array, only needed for the 2D spinup
ZS_NAME = "zs"               # upper-surface array, only needed for the 2D spinup
UNITS = 1e3                  # divide coordinates by this (1e3 -> km)

LAYOUT = (2, 2)              # (rows, columns)
FIGSIZE = (14, 8)
OUTFILE = "cross_sections_BP_FS.png"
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


def read_columns(path, fields):
    """Reduce a mesh to one entry per (x, y) column near the cut.

    Returns a dict with the column positions in km ("xy"), a triangulation ("tri"),
    the base "zb" and upper surface "zs" (from node heights for 3D meshes), plus any
    of the point arrays in `fields` ({key: array name}) taken at the lowest node."""
    mesh = load_last_step(path)
    pts = mesh.points
    c = (pts[:, 0] if SECTION_AXIS == "x" else pts[:, 1]) / UNITS
    keep = np.abs(c - SECTION_AT) <= BAND
    if not keep.any():
        raise ValueError(f"No mesh nodes within {BAND} km of {SECTION_AXIS} = {SECTION_AT} km")

    sub = pts[keep]
    uxy, inv = np.unique(np.round(sub[:, :2], 3), axis=0, return_inverse=True)
    inv = inv.ravel()
    z = sub[:, 2]
    n = len(uxy)

    out = {"xy": uxy / UNITS}
    out["tri"] = mtri.Triangulation(out["xy"][:, 0], out["xy"][:, 1])

    # lowest node of every column (column i is position i)
    order = np.argsort(z, kind="stable")
    _, first = np.unique(inv[order], return_index=True)
    sel = order[first]

    if np.ptp(z) > 1e-6:                       # 3D mesh: geometry from node heights
        zb = np.full(n, np.inf)
        zs = np.full(n, -np.inf)
        np.minimum.at(zb, inv, z)
        np.maximum.at(zs, inv, z)
        out["zb"], out["zs"] = zb, zs

    lookup = {k.lower(): k for k in mesh.point_data.keys()}
    for key, name in fields.items():
        if key in out or name.lower() not in lookup:
            continue
        out[key] = np.asarray(mesh.point_data[lookup[name.lower()]]).ravel()[keep][sel]
    return out


_cache = {}


def columns_for(path):
    if path not in _cache:
        _cache[path] = read_columns(path, {"bed": BEDROCK_NAME})
    return _cache[path]


def along_section(cols, key, s):
    """Interpolate column array `key` onto the section line (NaN outside the mesh)."""
    f = mtri.LinearTriInterpolator(cols["tri"], cols[key])
    if SECTION_AXIS == "x":
        px, py = np.full_like(s, SECTION_AT), s
    else:
        px, py = s, np.full_like(s, SECTION_AT)
    return np.ma.filled(f(px, py), np.nan)


s = np.linspace(SECTION_RANGE[0], SECTION_RANGE[1], 1500)   # horizontal coordinate, km
zvals = []                                                   # to set common z limits

# --- spinup: bedrock for every panel, and the spinup ice lines if available ---
print("Spinup (bedrock + ice geometry)")
spin = read_columns(SPINUP_PATH, {"bed": BEDROCK_NAME, "zb": ZB_NAME, "zs": ZS_NAME})
if "bed" not in spin:
    raise KeyError(f"'{BEDROCK_NAME}' not found in the spinup file")
bed_line = along_section(spin, "bed", s)
zvals.append(bed_line)

spin_lines = None
if "zb" in spin and "zs" in spin:
    spin_lines = (along_section(spin, "zs", s), along_section(spin, "zb", s))
    zvals.extend(spin_lines)
else:
    print(f"  spinup has no '{ZS_NAME}'/'{ZB_NAME}' arrays: spinup ice lines are skipped")

rows, cols_n = LAYOUT
fig, axes = plt.subplots(rows, cols_n, figsize=FIGSIZE, sharex=True, sharey=True,
                         constrained_layout=True)
axes_flat = np.atleast_1d(axes).ravel()

for ax, panel in zip(axes_flat, PANELS):
    print(f"\nPanel: {panel['title']}")

    ax.axhline(0.0, color="#5dade2", lw=1.0, zorder=1)            # sea level

    if spin_lines is not None:
        st = EXPERIMENTS["spinup"]
        for line in spin_lines:
            ax.plot(s, line, color=SPINUP_COLOR, ls=st["ls"], lw=st["lw"], zorder=2)

    for key, _name, color in MODELS:
        for run in panel.get(key, []):
            print(f"{key} {run['label']}")
            cols = columns_for(run["path"])
            st = EXPERIMENTS[run["label"]]
            for k in ("zs", "zb"):                                  # upper surface and base
                line = along_section(cols, k, s)
                zvals.append(line)
                ax.plot(s, line, color=color, ls=st["ls"], lw=st["lw"], zorder=3)

    ax.set_title(panel["title"])

# vertical limits shared by all panels
if ZLIM is None:
    allz = np.concatenate([np.asarray(v, float).ravel() for v in zvals])
    zlo, zhi = np.nanmin(allz), np.nanmax(allz)
    pad = 0.05 * (zhi - zlo)
    ZLIM_USED = (zlo - pad, zhi + pad)
else:
    ZLIM_USED = ZLIM
axes_flat[0].set_xlim(*SECTION_RANGE)
axes_flat[0].set_ylim(*ZLIM_USED)

# bedrock as a grey fill below the bed line
for ax in axes_flat[:len(PANELS)]:
    ax.fill_between(s, bed_line, ZLIM_USED[0], color="0.75", lw=0, zorder=0)
    ax.grid(alpha=0.25)

xlabel = "y (km)" if SECTION_AXIS == "x" else "x (km)"
for ax in np.atleast_2d(axes)[-1, :]:
    ax.set_xlabel(xlabel)
for ax in np.atleast_2d(axes)[:, 0]:
    ax.set_ylabel("Elevation (m)")

# one shared legend: colours = models, line styles = experiments
handles = [plt.Line2D([], [], color=c, lw=2.4, label=name) for _k, name, c in MODELS]
handles += [plt.Line2D([], [], color=(SPINUP_COLOR if exp == "spinup" else "0.4"),
                       ls=st["ls"], lw=max(st["lw"], 1.5), label=exp)
            for exp, st in EXPERIMENTS.items()]
handles += [Patch(facecolor="0.75", label="Bedrock"),
            plt.Line2D([], [], color="#5dade2", lw=1.0, label="Sea level")]
fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)

where = f"{SECTION_AXIS} = {SECTION_AT:g} km"
fig.suptitle(f"Ice cross section at {where} (upper surface and base), final time step")
fig.savefig(OUTFILE, dpi=300)
plt.show()