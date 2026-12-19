#!/usr/bin/env python3
"""Regrid an Elmer VTU/PVTU output onto a structured 2D grid and write NetCDF,
for use as an initial condition via Elmer/Ice's GridDataReader solver.

Works for 2D meshes (e.g. SSA) and 3D vertically extruded meshes (BP, FS).

WHY THIS VERSION EXISTS
-----------------------
The earlier 3D script probed the mesh at a point slightly inside the bed or
surface (--eps) using VTK's sample(). That point lies between two node layers,
so the value is a blend of the real node value and the neighbouring layer. For
variables that are only defined on one boundary (zb, bedrock, h, groundedmask
on the bed; zs on the surface in FS) the other layer holds zeros, which pulls
the result towards zero by a few percent.

This version never interpolates vertically. The mesh is a vertical extrusion,
so every (x, y) column has exactly one bottom node and one top node. For each
column the script reads the value AT the bottom node and/or AT the top node,
then interpolates horizontally (linear inside the mesh, nearest outside)
onto the output grid. Zero-filled placeholder layers are never touched.

USAGE (3D meshes)
-----------------
Either read the same fields (--variables, default all) at the bed, the surface
or both with --layer {bottom,top,both} (shortcuts: --layer-bottom, --layer-top,
--layer-both), or say which plane each variable should be read from:

  --bed-variables   variables read at the bottom node of each column
  --surf-variables  variables read at the top node of each column

Use the plane where the variable actually exists:
  BP: h, zb, groundedmask, bedrock live on the bed;  zs is defined everywhere
  FS: zb, groundedmask, bedrock live on the bed;      zs lives on the surface;
      velocity and pressure exist everywhere

Output names get a suffix: <name>_bed / <name>_surf (use --no-suffix to drop
it when only one plane is requested). Vector fields are split into
<name>_1, <name>_2, ... ; an all-zero padded third component is dropped, and
--horizontal keeps only the first two components.

--geometry additionally writes zb_mesh, zs_mesh and h_mesh, taken directly from
the z coordinates of each column's bottom and top node. These are the actual
mesh geometry and need no solver variable to be defined.

On 3D meshes the script always prints a consistency report comparing the
stored zb, zs and h fields with the mesh geometry, which shows whether any of
them is stale or inconsistent.

For 2D meshes use --variables (default: all point-data fields).

Grid construction: the x/y extent is the mesh bounding box. Without --dx the
extent is split into --ncells cells per axis. With --dx (and optionally --dy)
the cell count is rounded up and the leftover is split as padding on both
sides, so the grid fully covers the mesh. Grid points outside the mesh take the
value of the nearest mesh column.

Examples
--------
  python regrid_vtu_columns.py BP_r_t0200.pvtu --list-variables

  # BP end state -> initial condition for 1ra
  python regrid_vtu_columns.py BP_r_t0200.pvtu -o try_1.nc --dx 500 \\
      --bed-variables h zb groundedmask "horizontal velocity" bedrock zs \\
      --surf-variables zs --geometry

  # FS end state
  python regrid_vtu_columns.py FS_r_t0200.pvtu -o FS_end.nc --dx 500 \\
      --bed-variables zb groundedmask bedrock velocity --surf-variables zs \\
      --horizontal --geometry

  # 2D SSA
  python regrid_vtu_columns.py SSA_r_t0200.pvtu -o ssa_end.nc --dx 500
"""
import argparse
import math
import re

import numpy as np
import pyvista as pv
from netCDF4 import Dataset
from scipy.spatial import Delaunay, cKDTree


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def sanitize_name(name):
    return name.strip().replace(" ", "_")


def norm_key(name):
    """Case/space/underscore-insensitive key for matching field names."""
    return re.sub(r"[\s_]+", " ", name.strip().lower())


def resolve(name, available):
    """Find the real point-data name for a user-supplied one."""
    if name in available:
        return name
    hits = [a for a in available if norm_key(a) == norm_key(name)]
    if len(hits) == 1:
        return hits[0]
    raise KeyError(f"{name!r} not found in point data; available: "
                   f"{list(available)}")


def is_3d(mesh):
    xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
    return (zmax - zmin) > 1e-6 * max(xmax - xmin, ymax - ymin)


def list_variables(mesh):
    xmin, xmax, ymin, ymax, zmin, zmax = mesh.bounds
    print(f"bounding box: x in [{xmin}, {xmax}], y in [{ymin}, {ymax}], "
          f"z in [{zmin}, {zmax}]")
    print(f"mesh is {'3D' if is_3d(mesh) else '2D (flat)'}")
    print(f"n points: {mesh.n_points}")
    print("point data fields:")
    for name in mesh.point_data.keys():
        arr = mesh.point_data[name]
        ncomp = arr.shape[1] if arr.ndim > 1 else 1
        print(f"  {name!r}: {ncomp} component(s), dtype={arr.dtype}")


def build_axis(vmin, vmax, dx, ncells_default):
    extent = vmax - vmin
    if dx is None:
        n_cells = ncells_default
        dx = extent / n_cells
        pad = 0.0
    else:
        n_cells = max(1, math.ceil(extent / dx))
        pad = n_cells * dx - extent
    v0 = vmin - pad / 2.0
    return v0 + dx * np.arange(n_cells + 1)


def component_count(arr, horizontal):
    """Number of scalar components to write (0 = plain scalar field)."""
    if arr.ndim == 1:
        return 0
    ncomp = arr.shape[1]
    if ncomp == 3 and np.all(arr[:, 2] == 0):
        ncomp = 2
    if horizontal and ncomp >= 2:
        ncomp = 2
    return ncomp


# --------------------------------------------------------------------------
# columns: one bottom node and one top node per (x, y)
# --------------------------------------------------------------------------
def column_nodes(pts, decimals):
    """Group nodes into vertical columns by rounded (x, y).

    Returns (bottom_idx, top_idx): for each column the index of its lowest
    and highest node. Nodes duplicated across mesh partitions fall in the same
    column and are harmless.
    """
    xy = np.round(pts[:, :2], decimals)
    _, inv = np.unique(xy, axis=0, return_inverse=True)
    inv = inv.ravel()
    order = np.lexsort((pts[:, 2], inv))      # by column, then by z
    g = inv[order]
    first = np.r_[True, g[1:] != g[:-1]]
    last = np.r_[g[1:] != g[:-1], True]
    return order[first], order[last]


class HorizontalInterpolator:
    """Linear interpolation on a Delaunay triangulation of the column (x, y)
    positions, with nearest-column fill for grid points outside the mesh.
    Weights are computed once and reused for every field."""

    def __init__(self, xy, qx, qy):
        q = np.column_stack([qx, qy])
        tri = Delaunay(xy)
        simplex = tri.find_simplex(q)
        inside = simplex >= 0
        w = np.zeros((len(q), 3))
        verts = np.zeros((len(q), 3), dtype=int)
        if inside.any():
            s = simplex[inside]
            T = tri.transform[s]                       # (n, 3, 2)
            d = q[inside] - T[:, 2]
            b = np.einsum("nij,nj->ni", T[:, :2, :], d)
            w[inside] = np.column_stack([b, 1.0 - b.sum(axis=1)])
            verts[inside] = tri.simplices[s]
        bad = ~inside | ~np.isfinite(w).all(axis=1)
        self.inside = ~bad
        self.w = w
        self.verts = verts
        self.bad = bad
        if bad.any():
            _, self.nearest = cKDTree(xy).query(q[bad])
        self.n_outside = int(bad.sum())

    def __call__(self, vals):
        vals = np.asarray(vals, dtype=float)
        out = np.empty(len(self.w))
        ok = self.inside
        out[ok] = (self.w[ok] * vals[self.verts[ok]]).sum(axis=1)
        if self.bad.any():
            out[self.bad] = vals[self.nearest]
        return out


# --------------------------------------------------------------------------
# consistency report
# --------------------------------------------------------------------------
def report_consistency(mesh, pts, bot, top):
    zb_mesh = pts[bot, 2]
    zs_mesh = pts[top, 2]
    h_mesh = zs_mesh - zb_mesh
    print(f"mesh columns: {len(bot)}; thickness from mesh z: "
          f"min {h_mesh.min():.3f}, max {h_mesh.max():.3f}")
    checks = {"zb": (bot, zb_mesh), "zs": (top, zs_mesh), "h": (bot, h_mesh)}
    print("stored field vs mesh geometry (|difference| in m):")
    found = False
    for name in mesh.point_data.keys():
        key = norm_key(name)
        if key in checks:
            idx, ref = checks[key]
            vals = np.asarray(mesh.point_data[name], dtype=float)
            if vals.ndim > 1:
                continue
            d = np.abs(vals[idx] - ref)
            where = "bottom" if idx is bot else "top"
            print(f"  {name!r} at {where} node: max {d.max():.4g}, "
                  f"mean {d.mean():.4g}")
            found = True
    if not found:
        print("  (no zb / zs / h fields in this file)")


# --------------------------------------------------------------------------
# regridding
# --------------------------------------------------------------------------
def build_layout(mesh, names, horizontal):
    """Fixed component layout: list of (field, output base name, component)."""
    avail = list(mesh.point_data.keys())
    layout = []
    for name in names:
        real = resolve(name, avail)
        nc = component_count(mesh.point_data[real], horizontal)
        if nc == 0:
            layout.append((real, sanitize_name(real), None))
        else:
            for i in range(nc):
                layout.append((real, f"{sanitize_name(real)}_{i + 1}", i))
    return layout


def regrid(mesh, variables, bed_vars, surf_vars, dx, dy, ncells,
           horizontal, xy_round, geometry, no_suffix):
    xmin, xmax, ymin, ymax, _, _ = mesh.bounds
    x = build_axis(xmin, xmax, dx, ncells)
    y = build_axis(ymin, ymax, dy if dy is not None else dx, ncells)
    nx, ny = len(x), len(y)
    X, Y = np.meshgrid(x, y)                 # shape (ny, nx)
    qx, qy = X.ravel(), Y.ravel()
    pts = np.asarray(mesh.points)
    fields = {}

    if is_3d(mesh):
        if not (bed_vars or surf_vars or geometry):
            raise SystemExit("3D mesh: give --bed-variables and/or "
                             "--surf-variables (and/or --geometry)")
        bot, top = column_nodes(pts, xy_round)
        report_consistency(mesh, pts, bot, top)

        planes = []   # (tag, node indices, variable names)
        if bed_vars:
            planes.append(("bed", bot, bed_vars))
        if surf_vars:
            planes.append(("surf", top, surf_vars))
        if no_suffix and len(planes) > 1:
            raise SystemExit("--no-suffix needs exactly one of "
                             "--bed-variables / --surf-variables")

        # one triangulation for the whole mesh: columns share (x, y)
        interp = HorizontalInterpolator(pts[bot, :2], qx, qy)
        print(f"grid points outside the mesh (nearest-column fill): "
              f"{interp.n_outside} of {len(qx)}")

        for tag, idx, names in planes:
            suffix = "" if no_suffix else f"_{tag}"
            for field, base, comp in build_layout(mesh, names, horizontal):
                vals = np.asarray(mesh.point_data[field], dtype=float)
                vals = vals if comp is None else vals[:, comp]
                fields[base + suffix] = interp(vals[idx]).reshape(ny, nx)

        if geometry:
            zb_mesh = pts[bot, 2]
            zs_mesh = pts[top, 2]
            fields["zb_mesh"] = interp(zb_mesh).reshape(ny, nx)
            fields["zs_mesh"] = interp(zs_mesh).reshape(ny, nx)
            fields["h_mesh"] = interp(zs_mesh - zb_mesh).reshape(ny, nx)
    else:
        # flat mesh: every node is its own column
        if bed_vars or surf_vars:
            print("note: 2D mesh, --bed-variables/--surf-variables ignored; "
                  "use --variables")
        interp = HorizontalInterpolator(pts[:, :2], qx, qy)
        print(f"grid points outside the mesh (nearest fill): "
              f"{interp.n_outside} of {len(qx)}")
        for field, base, comp in build_layout(mesh, variables, horizontal):
            vals = np.asarray(mesh.point_data[field], dtype=float)
            vals = vals if comp is None else vals[:, comp]
            fields[base] = interp(vals).reshape(ny, nx)
    return x, y, fields


# --------------------------------------------------------------------------
# output
# --------------------------------------------------------------------------
def write_netcdf(path, x, y, fields, x_name, y_name):
    with Dataset(path, "w") as nc:
        nc.createDimension(x_name, len(x))
        nc.createDimension(y_name, len(y))
        nc.createVariable(x_name, "f8", (x_name,))[:] = x
        nc.createVariable(y_name, "f8", (y_name,))[:] = y
        for name, values in fields.items():
            nc.createVariable(name, "f8", (y_name, x_name))[:, :] = values


def suggest_target(name):
    """Best-guess Elmer variable name for a regridded field (a starting point
    only; edit to match your sif)."""
    base = re.sub(r"_(bed|surf)$", "", name)
    plane = name[len(base) + 1:] if name != base else ""
    if base == "zs" and plane == "bed":
        return "bottom zs"
    if base.endswith("_mesh"):
        return base[:-5] + " (geometry from mesh)"
    m = re.match(r"(.*)_(\d)$", base)
    if m:
        return f"{m.group(1).replace('_', ' ')} {m.group(2)}"
    return base.replace("_", " ")


def print_sif_snippet(fields, x_name, y_name, netcdf_path):
    print("\n--- Elmer sif snippet to read this back in (GridDataReader) ---")
    print("Solver N")
    print('  Exec Solver = "Before all"')
    print('  Equation = "GridDataReader"')
    print('  Procedure = "GridDataReader" "GridDataReader"')
    print(f'  Filename = File "{netcdf_path}"')
    print(f'  X Dim Name = String "{x_name}"')
    print(f'  Y Dim Name = String "{y_name}"')
    for i, name in enumerate(fields, start=1):
        print(f'  Variable {i} = String "{name}"')
        print(f'  Target Variable {i} = String "{suggest_target(name)}"')
    print("End\n")


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", help="input .pvtu or .vtu file")
    p.add_argument("--list-variables", action="store_true",
                   help="list point-data fields and the bounding box, then "
                        "exit")
    p.add_argument("--output", "-o", help="output NetCDF file path")
    p.add_argument("--variables", nargs="+", default=None,
                   help="2D meshes: fields to regrid (default: all)")
    p.add_argument("--bed-variables", nargs="+", default=None,
                   help="3D meshes: fields read at the bottom node of each "
                        "column")
    p.add_argument("--surf-variables", nargs="+", default=None,
                   help="3D meshes: fields read at the top node of each "
                        "column")
    p.add_argument("--layer", choices=["bottom", "top", "both"], default=None,
                   help="3D meshes: read --variables (default: all fields) at "
                        "the bottom node, the top node, or both of each "
                        "column (suffixes _bed / _surf). Can be combined "
                        "with --bed-variables / --surf-variables")
    p.add_argument("--layer-bottom", dest="layer", action="store_const",
                   const="bottom", help="shortcut for --layer bottom")
    p.add_argument("--layer-top", dest="layer", action="store_const",
                   const="top", help="shortcut for --layer top")
    p.add_argument("--layer-both", dest="layer", action="store_const",
                   const="both", help="shortcut for --layer both")
    p.add_argument("--geometry", action="store_true",
                   help="3D meshes: also write zb_mesh, zs_mesh, h_mesh from "
                        "the mesh node coordinates")
    p.add_argument("--no-suffix", action="store_true",
                   help="do not append _bed/_surf (one plane only)")
    p.add_argument("--horizontal", action="store_true",
                   help="keep only the first two components of vector fields")
    p.add_argument("--xy-round", type=int, default=3,
                   help="decimals used to group nodes into vertical columns "
                        "(default 3)")
    p.add_argument("--dx", type=float, default=None,
                   help="grid cell size in x, m (default: split extent into "
                        "--ncells cells)")
    p.add_argument("--dy", type=float, default=None,
                   help="grid cell size in y, m (default: same as --dx if "
                        "given, else split extent into --ncells cells)")
    p.add_argument("--ncells", type=int, default=100,
                   help="cells per axis when --dx/--dy are not given "
                        "(default 100)")
    p.add_argument("--x-name", default="x", help="x dimension/variable name")
    p.add_argument("--y-name", default="y", help="y dimension/variable name")
    return p.parse_args()


def main():
    args = parse_args()
    mesh = pv.read(args.input)

    if args.list_variables:
        list_variables(mesh)
        return
    if not args.output:
        raise SystemExit("--output is required unless --list-variables is "
                         "given")

    variables = args.variables or list(mesh.point_data.keys())
    bed_vars = list(args.bed_variables or [])
    surf_vars = list(args.surf_variables or [])
    if args.layer:
        if is_3d(mesh):
            if args.layer in ("bottom", "both"):
                bed_vars += variables
            if args.layer in ("top", "both"):
                surf_vars += variables
            # drop duplicates, keep order
            bed_vars = list(dict.fromkeys(bed_vars))
            surf_vars = list(dict.fromkeys(surf_vars))
        else:
            print("note: 2D mesh, --layer ignored")
    x, y, fields = regrid(mesh, variables, bed_vars or None,
                          surf_vars or None, args.dx, args.dy, args.ncells,
                          args.horizontal, args.xy_round, args.geometry,
                          args.no_suffix)
    write_netcdf(args.output, x, y, fields, args.x_name, args.y_name)

    xmin, xmax, ymin, ymax, _, _ = mesh.bounds
    print(f"source bounds: x in [{xmin}, {xmax}], y in [{ymin}, {ymax}]")
    print(f"output grid: {len(x)} x {len(y)} points, "
          f"x in [{x[0]}, {x[-1]}], y in [{y[0]}, {y[-1]}]")
    print(f"wrote {args.output}")
    print_sif_snippet(fields, args.x_name, args.y_name, args.output)


if __name__ == "__main__":
    main()