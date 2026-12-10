#!/usr/bin/env python3
"""
Poisson-surface bathymetry prior for small lakes.

Script was written by AI

Idea
----
Solve  -laplacian(u) = 1  inside each lake polygon with u = 0 on the shoreline
(and around islands). u is a smooth "bowl" that is deepest away from shore and
adapts to the lake's shape (think of a membrane pushed down under uniform load).
Depth is then modelled as proportional to u, with the proportionality constant
estimated from your depth points:

  mode "raw":   depth = k * u            (u in m^2; k shared across lakes, i.e.
                                          a common bowl curvature)
  mode "norm":  depth = zmax * u/max(u)  (each lake gets its own max depth)

Per-lake constants are fitted by least squares through the origin (depth is 0
at the shore), then shrunk toward the pooled (median) value across lakes:

  p = (n * p_lake + n0 * p_pool) / (n + n0)

so lakes with few points lean on the other lakes, and lakes with no points get
the pooled value.

Inputs
------
* lake polygons (any OGR format, projected CRS in metres, one lake id column;
  holes = islands are respected)
* depth points (same CRS or reprojectable; one depth column)

Outputs
-------
* <outdir>/<lake>_depth.tif   float32, same units as your depth column, NaN
                              outside the lake
* <outdir>/summary.csv        fitted parameters per lake
* printed cross-validation table (within-lake leave-one-out, leave-lake-out,
  and a constant-depth baseline)

Example
-------
python bathymetry-poisson.py --lakes lakes.gpkg --lake-col lake_id \
    --points depths.gpkg --depth-col depth_cm --res 2 --outdir bathy_out
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, sparse
from scipy.sparse.linalg import cg, spsolve


# --------------------------------------------------------------------------
# Geometry -> grid
# --------------------------------------------------------------------------
def make_grid(geom, res):
    """Rasterise a (multi)polygon on a grid aligned to multiples of `res`.
    Returns (mask[bool, nrow x ncol], affine transform)."""
    from rasterio import features
    from rasterio.transform import from_origin

    minx, miny, maxx, maxy = geom.bounds
    x0 = np.floor(minx / res) * res - res
    y1 = np.ceil(maxy / res) * res + res
    ncol = int(np.ceil((maxx + res - x0) / res))
    nrow = int(np.ceil((y1 - (miny - res)) / res))
    transform = from_origin(x0, y1, res, res)
    mask = features.rasterize(
        [(geom, 1)], out_shape=(nrow, ncol), transform=transform,
        fill=0, dtype="uint8",
    ).astype(bool)
    return mask, transform


# --------------------------------------------------------------------------
# Poisson solve
# --------------------------------------------------------------------------
def solve_poisson(mask, res):
    """Solve -laplacian(u) = 1 on the True cells of `mask`, u = 0 outside.
    5-point stencil, Dirichlet boundary one cell beyond the mask edge.
    Returns u (m^2 if res is in metres), zeros outside the mask."""
    n = int(mask.sum())
    ids = -np.ones(mask.shape, dtype=np.int64)
    ids[mask] = np.arange(n)

    rows, cols = [], []
    for a, b in ((ids[:, :-1], ids[:, 1:]), (ids[:-1, :], ids[1:, :])):
        ok = (a >= 0) & (b >= 0)
        rows += [a[ok], b[ok]]
        cols += [b[ok], a[ok]]
    r, c = np.concatenate(rows), np.concatenate(cols)
    adj = sparse.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n))
    A = (4.0 * sparse.identity(n) - adj).tocsc()
    rhs = np.full(n, res ** 2)

    if n < 300_000:
        sol = spsolve(A, rhs)
    else:  # big lake: iterative solver (consider a coarser --res instead)
        try:
            sol, info = cg(A, rhs, rtol=1e-8, maxiter=20000)
        except TypeError:  # SciPy < 1.12 uses `tol`
            sol, info = cg(A, rhs, tol=1e-8, maxiter=20000)
        if info != 0:
            raise RuntimeError("CG did not converge; try a coarser --res")

    u = np.zeros(mask.shape)
    u[mask] = sol
    return u


# --------------------------------------------------------------------------
# Points -> pixels (snapping points that fall just outside the raster mask)
# --------------------------------------------------------------------------
def points_to_pixels(mask, transform, xs, ys, res):
    inv = ~transform
    cc, rr = inv * (np.asarray(xs), np.asarray(ys))
    rr = np.clip(np.floor(rr).astype(int), 0, mask.shape[0] - 1)
    cc = np.clip(np.floor(cc).astype(int), 0, mask.shape[1] - 1)
    dist, (ir, ic) = ndimage.distance_transform_edt(~mask, return_indices=True)
    return ir[rr, cc], ic[rr, cc], dist[rr, cc] * res


# --------------------------------------------------------------------------
# Parameter fitting
# --------------------------------------------------------------------------
def feature_pts(lake, mode):
    x = lake["u_pt"]
    return x / lake["umax"] if mode == "norm" else x


def feature_raster(lake, mode):
    return lake["u"] / lake["umax"] if mode == "norm" else lake["u"]


def fit_param(x, z):
    """Least squares through the origin, clipped at >= 0."""
    d = float(np.dot(x, x))
    return max(float(np.dot(x, z)) / d, 0.0) if d > 0 else 0.0


def pool_param(lakes, mode, min_pts, exclude=None):
    vals = [
        fit_param(feature_pts(L, mode), L["z"])
        for L in lakes
        if L["id"] != exclude and len(L["z"]) >= min_pts
    ]
    return float(np.median(vals)) if vals else np.nan


def shrink(p_lake, n, p_pool, n0):
    return p_pool if n == 0 else (n * p_lake + n0 * p_pool) / (n + n0)


# --------------------------------------------------------------------------
# Cross-validation
# --------------------------------------------------------------------------
def cross_validate(lakes, mode, n0, min_pts):
    recs = []
    for L in lakes:
        n = len(L["z"])
        if n == 0:
            continue
        x, z = feature_pts(L, mode), L["z"]
        pool = pool_param(lakes, mode, min_pts, exclude=L["id"])
        other = np.concatenate([M["z"] for M in lakes if M["id"] != L["id"] and len(M["z"])])
        const = other.mean() if len(other) else np.nan
        for j in range(n):
            keep = np.arange(n) != j
            if keep.any():
                p = shrink(fit_param(x[keep], z[keep]), int(keep.sum()), pool, n0)
            else:
                p = pool
            recs.append(dict(
                lake=L["id"], obs=z[j],
                loo=p * x[j],            # fit on other points of this lake + pool
                lolo=pool * x[j],        # lake unseen: pooled parameter only
                const=const,             # baseline: mean depth of other lakes' points
            ))
    return pd.DataFrame(recs)


def cv_report(cv):
    rows = []
    for name in ("loo", "lolo", "const"):
        err = cv[name] - cv["obs"]
        rows.append(dict(method=name, RMSE=np.sqrt(np.nanmean(err ** 2)),
                         MAE=np.nanmean(np.abs(err)), bias=np.nanmean(err)))
    return pd.DataFrame(rows).round(2)


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
def load_inputs(a):
    import geopandas as gpd

    lakes = gpd.read_file(a.lakes, layer=a.lake_layer) if a.lake_layer else gpd.read_file(a.lakes)
    if lakes.crs is None or not lakes.crs.is_projected:
        raise SystemExit("Lake polygons need a projected CRS in metres.")
    lakes = lakes[[a.lake_col, "geometry"]].copy()
    lakes["geometry"] = lakes.geometry.make_valid()
    lakes = lakes.dissolve(by=a.lake_col).reset_index()

    pts = gpd.read_file(a.points, layer=a.points_layer) if a.points_layer else gpd.read_file(a.points)
    pts = pts[[a.depth_col, "geometry"]].dropna().to_crs(lakes.crs)

    # assign each point to a lake (inside = distance 0; else nearest within snap_m)
    j = gpd.sjoin_nearest(pts, lakes, how="left", max_distance=a.snap_m, distance_col="d_lake")
    j = j[~j.index.duplicated()]
    n_bad = int(j[a.lake_col].isna().sum())
    if n_bad:
        print(f"WARNING: {n_bad} points are > {a.snap_m} m from any lake and were dropped.")
    return lakes, j.dropna(subset=[a.lake_col])


def build_lakes(lakes, pts, a):
    out = []
    for _, row in lakes.iterrows():
        lid = row[a.lake_col]
        mask, transform = make_grid(row.geometry, a.res)
        u = solve_poisson(mask, a.res)
        p = pts[pts[a.lake_col] == lid]
        if len(p):
            r, c, snap = points_to_pixels(mask, transform, p.geometry.x, p.geometry.y, a.res)
            u_pt, z = u[r, c], p[a.depth_col].to_numpy(float)
        else:
            u_pt, z, snap = np.array([]), np.array([]), np.array([])
        out.append(dict(id=lid, mask=mask, transform=transform, u=u, umax=u.max(),
                        u_pt=u_pt, z=z, snap=snap, area_ha=mask.sum() * a.res ** 2 / 1e4))
        print(f"  lake {lid}: {mask.sum()} cells, {len(z)} points, "
              f"u_max={u.max():.0f} m^2, {int((snap > a.res).sum())} points snapped")
    return out


def write_raster(path, arr, transform, crs):
    import rasterio
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[0], width=arr.shape[1],
                       count=1, dtype="float32", crs=crs, transform=transform, nodata=np.nan,
                       compress="deflate") as dst:
        dst.write(arr.astype("float32"), 1)


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lakes", required=True)
    ap.add_argument("--lake-layer")
    ap.add_argument("--lake-col", default="groupID", help="lake id column in the polygon layer")
    ap.add_argument("--points", required=True)
    ap.add_argument("--points-layer")
    ap.add_argument("--depth-col", default="Depth_cm")
    ap.add_argument("--res", type=float, default=10.0, help="raster resolution in m")
    ap.add_argument("--mode", choices=["raw", "norm"], default="raw")
    ap.add_argument("--n0", type=float, default=10.0,
                    help="shrinkage strength: pseudo-count given to the pooled value")
    ap.add_argument("--min-pts", type=int, default=3,
                    help="min points for a lake to contribute to the pooled value")
    ap.add_argument("--snap-m", type=float, default=15.0,
                    help="max distance outside a polygon to still assign a point to it")
    ap.add_argument("--max-depth", type=float, default=None,
                    help="optional cap on predicted depth (depth units)")
    ap.add_argument("--outdir", default="bathy_out")
    a = ap.parse_args()

    lakes_gdf, pts = load_inputs(a)
    print("Building grids and solving Poisson problems...")
    lakes = build_lakes(lakes_gdf, pts, a)

    print(f"\nCross-validation, mode={a.mode} (depth units as in input):")
    cv = cross_validate(lakes, a.mode, a.n0, a.min_pts)
    print(cv_report(cv).to_string(index=False))
    print("  loo   = within-lake leave-one-out (optimistic: nearby points are correlated)\n"
          "  lolo  = lake unseen, pooled parameter only\n"
          "  const = baseline predicting mean depth of other lakes' points\n")

    pool = pool_param(lakes, a.mode, a.min_pts)
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    summary = []
    for L in lakes:
        n = len(L["z"])
        p_fit = fit_param(feature_pts(L, a.mode), L["z"]) if n else np.nan
        p = shrink(p_fit, n, pool, a.n0)
        depth = np.where(L["mask"], p * feature_raster(L, a.mode), np.nan)
        if a.max_depth is not None:
            depth = np.minimum(depth, a.max_depth)
        write_raster(outdir / f"{L['id']}_depth.tif", depth, L["transform"], lakes_gdf.crs)
        summary.append(dict(lake=L["id"], n_points=n, area_ha=round(L["area_ha"], 2),
                            param_fit=p_fit, param_used=p, pred_max_depth=np.nanmax(depth),
                            n_snapped=int((L["snap"] > a.res).sum()),
                            max_snap_m=float(L["snap"].max()) if n else 0.0))
    pd.DataFrame(summary).to_csv(outdir / "summary.csv", index=False)
    print(f"Wrote {len(lakes)} rasters + summary.csv to {outdir}/")
    print("Check pred_max_depth in summary.csv: values far beyond plausible lake depth mean "
          "the near-shore slope is being extrapolated into the centre (consider --max-depth).")


if __name__ == "__main__":
    main()