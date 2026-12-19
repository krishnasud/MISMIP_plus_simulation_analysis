"""
Grounding line (groundedmask = 0) at the last time step for spinup, Ice1r and
Ice1ra, from SSA, Blatter-Pattyn and Full-Stokes runs (same viscosity), all on
one figure over a light bedrock background.

  colour     -> model       (SSA / BP / FS)
  line style -> experiment  (spinup / 1r / 1ra)

Meshes are reduced to the LOWEST node of every (x, y) column, which handles the
2D SSA mesh and the 3D BP / FS meshes (where groundedmask only exists on the
lower surface) in the same way.

Install once:  pip install pyvista matplotlib numpy
"""
import glob
import re
from pathlib import Path

import numpy as np
import pyvista as pv
import matplotlib.pyplot as plt

# ------------------------- EDIT THIS SECTION -------------------------
# For each model: three runs (spinup, 1r, 1ra). "path" is either a .pvd file,
# or a glob pattern for the per-timestep files (.vtu or .pvtu). The last time
# step is picked automatically. FILL IN the BP and FS paths.
MODELS = [
    {
        "label": "SSA", "color": "#1f77b4",
        "runs": {
            "spinup": 
            "1r":     
            "1ra":    
        },
    },
    {
        "label": "Blatter-Pattyn", "color": "#d62728",
        "runs": {
        ##    "spinup": 
            "1r":    
            "1ra":    
        },
    },
    {
        "label": "Full-Stokes", "color": "#2ca02c",
        "runs": {
        ##    "spinup": 
            "1r":     
            ##"1ra":   
        },
    },
]

# line style per experiment
EXPERIMENTS = {
    "spinup": {"ls": "-",  "lw": 2.4},
    "1r":     {"ls": "--", "lw": 2.0},
    "1ra":    {"ls": ":",  "lw": 2.4},
}

MASK_NAME = "groundedmask"   # matched case-insensitively
LEVEL = 0.0                  # contour level
BEDROCK_NAME = "bedrock"     # matched case-insensitively
BEDROCK_MODEL = 0            # index in MODELS to read bedrock from (its spinup run)
BEDROCK_ALPHA = 0.35         # lower = lighter background
UNITS = 1e3                  # divide coordinates by this (1e3 -> km)
OUTFILE = "final_grounding_lines_all_models_Ice1_original_visc.png"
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
    """Return (x, y) and the values of array `name` on the lowest node of
    every (x, y) column, i.e. the lower surface of the mesh."""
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

    xy_b, v_b = pts[sel, :2], vals[sel]
    ok = np.isfinite(v_b)
    return xy_b[ok], v_b[ok]


fig, ax = plt.subplots(figsize=(9, 5.5), constrained_layout=True)

# --- bedrock background (same for all runs, so read it once) ---
print("Bedrock")
bed_path = next(iter(MODELS[BEDROCK_MODEL]["runs"].values()))   # that model's spinup
bed_mesh = load_last_step(bed_path)
bxy, bvals = get_bottom_field_xy(bed_mesh, BEDROCK_NAME)
bx, by = bxy[:, 0] / UNITS, bxy[:, 1] / UNITS

bed = ax.tripcolor(bx, by, bvals, shading="gouraud", cmap="Greys",
                   alpha=BEDROCK_ALPHA, zorder=0)
cbar = fig.colorbar(bed, ax=ax, pad=0.02, shrink=0.8)
cbar.set_label("Bedrock elevation (m)")

# --- grounding-line contours: colour = model, line style = experiment ---
for model in MODELS:
    for exp, path in model["runs"].items():
        print(f"{model['label']} {exp}")
        mesh = load_last_step(path)
        xy, vals = get_bottom_field_xy(mesh, MASK_NAME)
        x, y = xy[:, 0] / UNITS, xy[:, 1] / UNITS

        st = EXPERIMENTS[exp]
        ax.tricontour(x, y, vals, levels=[LEVEL], colors=[model["color"]],
                      linestyles=[st["ls"]], linewidths=[st["lw"]], zorder=3)

model_handles = [
    plt.Line2D([], [], color=m["color"], lw=2.4, label=m["label"])
    for m in MODELS
]

exp_handles = [
    plt.Line2D([], [], color="0.3", ls=st["ls"], lw=st["lw"], label=exp)
    for exp, st in EXPERIMENTS.items()
]

# Single legend call: no duplicate entries
handles = model_handles + exp_handles

fig.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.5, -0.02),
    ncol=6,
    frameon=False,
    columnspacing=1.5
)

ax.set_xlabel("x (km)")
ax.set_ylabel("y (km)")
ax.set_aspect("equal")
ax.set_xlim(400, 550)
ax.set_ylim(-40, 40)
ax.set_title("Grounding line at final time step")

fig.savefig(OUTFILE, dpi=300, bbox_inches="tight")
plt.show()
