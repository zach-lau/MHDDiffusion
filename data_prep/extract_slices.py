"""
Extract z = 0 (x3 = 0) cross-sections of all 7 MHD channels from PLUTO runs, and
build satellite-trajectory masks for the test set (for conditional generation).

Run layout (as produced by mykron's slurm-examples/pluto/run_pluto.sh):
    <experiment>/<experiment>-<i>/<experiment>-<i>.ini
    <experiment>/<experiment>-<i>/data/data.0005.vtk

Reading follows mykron's lib/pluto_wrappers.get_all: pyPLUTO pload of the final
snapshot (num=5), channels ['rho','vx1','vx2','vx3','Bx1','Bx2','Bx3'], arrays
indexed [x1, x2, x3].

Outputs (in --output-dir):
    <experiment>.npz
        fields      (N, 7, n1, n2) float32   z = 0 slice, indexed [x1, x2]
        channels    (7,)                    channel names
        runs        (N,)                    run directory names
        params      (N, P) float64          raw [Parameters] values from each run's ini
        param_names (P,)
        x1, x2      (n1,), (n2,)            cell-centre coordinates (planet radii)
        z_value     ()                      z of the slice (0.0)
        z_method    ()                      "linear" (interp between bracketing cells) or "nearest"

    <experiment>-masked.npz   (only with --mask)
        masks         (N*K, n1, n2) bool    True where the satellite observes
        masked_fields (N*K, 7, n1, n2) f32  fields * mask (0 where unobserved)
        source_index  (N*K,) int            row of <experiment>.npz each mask belongs to
        line_points   (N*K, L, 2)           chosen (x1, x2) point on each trajectory
        line_angles   (N*K, L)              direction angle in [0, pi)
        plus runs, x1, x2, channels, and the mask settings used.

Trajectory sampling: a point is drawn uniformly from the disk of radius
--point-radius (10 planet radii) and a direction angle uniformly from [0, pi).
The straight line through that point is drawn 3 pixels thick. Lines that would
cover any pixel of the planet (r <= 1) are rejected and redrawn.
"""
import argparse
import glob
import os
import re
import sys
from multiprocessing import Pool

import numpy as np

CHANNELS = ['rho', 'vx1', 'vx2', 'vx3', 'Bx1', 'Bx2', 'Bx3']


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #
def natural_key(s):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]


def list_runs(exp_dir):
    runs = []
    for name in sorted(os.listdir(exp_dir), key=natural_key):
        path = os.path.join(exp_dir, name)
        if name == "logs" or not os.path.isdir(path):
            continue
        runs.append((name, path))
    return runs


def find_ini(run_dir, run_name):
    ini = os.path.join(run_dir, f"{run_name}.ini")
    if os.path.exists(ini):
        return ini
    fallbacks = sorted(glob.glob(os.path.join(run_dir, "*.ini")))
    return fallbacks[0] if fallbacks else None


def z_weights(x3, z):
    """Indices/weights giving the value at x3 = z by linear interpolation."""
    k = int(np.searchsorted(x3, z))
    if k <= 0 or k >= len(x3):
        raise ValueError(f"z={z} outside grid [{x3[0]}, {x3[-1]}]")
    lo, hi = k - 1, k
    w_hi = (z - x3[lo]) / (x3[hi] - x3[lo])
    return lo, hi, 1.0 - w_hi, w_hi


def load_run(args):
    """Worker: returns (run_name, slice (7,n1,n2), params dict, x1, x2, x3) or (run_name, error)."""
    run_name, run_dir, snapshot, z, nearest = args
    try:
        import pyPLUTO as pypl
        from lib.read_config import parse_custom_ini

        ini = find_ini(run_dir, run_name)
        if ini is None:
            return run_name, "no .ini file"
        params = parse_custom_ini(ini)["Parameters"]

        data = pypl.pload.pload(snapshot, w_dir=os.path.join(run_dir, "data") + "/", datatype="vtk")
        x1 = np.asarray(data.x1, dtype=np.float64)
        x2 = np.asarray(data.x2, dtype=np.float64)
        x3 = np.asarray(data.x3, dtype=np.float64)

        out = np.empty((len(CHANNELS), len(x1), len(x2)), dtype=np.float32)
        if nearest:
            k = int(np.argmin(np.abs(x3 - z)))
            for c, name in enumerate(CHANNELS):
                out[c] = np.asarray(getattr(data, name))[:, :, k]
        else:
            lo, hi, wlo, whi = z_weights(x3, z)
            for c, name in enumerate(CHANNELS):
                v = np.asarray(getattr(data, name), dtype=np.float64)
                out[c] = wlo * v[:, :, lo] + whi * v[:, :, hi]
        return run_name, out, params, x1, x2, x3
    except Exception as e:  # keep going on broken/unfinished runs, like mykron does
        return run_name, f"{type(e).__name__}: {e}"


def extract_experiment(exp_dir, snapshot, z, nearest, workers):
    runs = list_runs(exp_dir)
    print(f"[{os.path.basename(exp_dir)}] {len(runs)} run directories", flush=True)
    jobs = [(name, path, snapshot, z, nearest) for name, path in runs]

    names, slices, params, grid, failed = [], [], [], None, []
    with Pool(workers) as pool:
        for i, res in enumerate(pool.imap(load_run, jobs)):
            if len(res) == 2:
                failed.append(res)
                print(f"  SKIP {res[0]}: {res[1]}", flush=True)
                continue
            name, out, p, x1, x2, x3 = res
            if grid is None:
                grid = (x1, x2, x3)
            elif not (np.allclose(grid[0], x1) and np.allclose(grid[1], x2) and np.allclose(grid[2], x3)):
                failed.append((name, "grid mismatch"))
                print(f"  SKIP {name}: grid differs from first run", flush=True)
                continue
            names.append(name)
            slices.append(out)
            params.append(p)
            if (i + 1) % 25 == 0:
                print(f"  {i + 1}/{len(jobs)} read", flush=True)

    if not slices:
        raise RuntimeError(f"No runs could be read from {exp_dir}")

    param_names = list(params[0].keys())
    param_arr = np.array([[float(p.get(k, np.nan)) for k in param_names] for p in params])
    print(f"[{os.path.basename(exp_dir)}] read {len(slices)} runs, skipped {len(failed)}", flush=True)
    return {
        "fields": np.stack(slices),
        "channels": np.array(CHANNELS),
        "runs": np.array(names),
        "params": param_arr,
        "param_names": np.array(param_names),
        "x1": grid[0],
        "x2": grid[1],
        "z_value": np.float64(z),
        "z_method": np.array("nearest" if nearest else "linear"),
    }, failed


# --------------------------------------------------------------------------- #
# Trajectory masks
# --------------------------------------------------------------------------- #
def sample_line(rng, point_radius, min_dist):
    """Point uniform in disk of radius point_radius, angle uniform in [0, pi);
    resample until the line's distance from the origin exceeds min_dist."""
    while True:
        r = point_radius * np.sqrt(rng.uniform())
        phi = rng.uniform(0, 2 * np.pi)
        p = np.array([r * np.cos(phi), r * np.sin(phi)])
        theta = rng.uniform(0, np.pi)
        d = np.array([np.cos(theta), np.sin(theta)])
        # perpendicular distance from origin to the line
        if abs(p[0] * d[1] - p[1] * d[0]) > min_dist:
            return p, theta


def rasterize_line(p, theta, x1, x2, thickness_px):
    """Boolean (n1, n2) mask of cells whose centre is within thickness/2 pixels of the line."""
    dx1, dx2 = np.mean(np.diff(x1)), np.mean(np.diff(x2))
    # work in pixel units so "3 pixels thick" is exact even if dx1 != dx2
    X1, X2 = np.meshgrid((x1 - p[0]) / dx1, (x2 - p[1]) / dx2, indexing="ij")
    d = np.array([np.cos(theta) / dx1, np.sin(theta) / dx2])
    d /= np.linalg.norm(d)
    dist = np.abs(X1 * d[1] - X2 * d[0])
    return dist < thickness_px / 2


def build_masks(data, n_masks, n_lines, thickness_px, point_radius, planet_radius, seed):
    rng = np.random.default_rng(seed)
    x1, x2 = data["x1"], data["x2"]
    pix = max(np.mean(np.diff(x1)), np.mean(np.diff(x2)))
    # keep every masked cell centre outside the planet
    min_dist = planet_radius + (thickness_px / 2) * pix

    N = data["fields"].shape[0]
    masks = np.zeros((N * n_masks, len(x1), len(x2)), dtype=bool)
    pts = np.zeros((N * n_masks, n_lines, 2))
    angs = np.zeros((N * n_masks, n_lines))
    src = np.repeat(np.arange(N), n_masks)
    for m in range(N * n_masks):
        for l in range(n_lines):
            p, th = sample_line(rng, point_radius, min_dist)
            masks[m] |= rasterize_line(p, th, x1, x2, thickness_px)
            pts[m, l], angs[m, l] = p, th

    # sanity check: no observed pixel inside the planet
    R2 = x1[:, None] ** 2 + x2[None, :] ** 2
    assert not (masks & (R2 <= planet_radius ** 2)[None]).any(), "mask intersects planet"

    masked = data["fields"][src] * masks[:, None, :, :]
    return {
        "masks": masks,
        "masked_fields": masked.astype(np.float32),
        "source_index": src,
        "line_points": pts,
        "line_angles": angs,
        "runs": data["runs"][src],
        "x1": x1,
        "x2": x2,
        "channels": data["channels"],
        "thickness_px": np.int64(thickness_px),
        "point_radius": np.float64(point_radius),
        "planet_radius": np.float64(planet_radius),
        "seed": np.int64(seed),
    }


def save_preview(data, mdata, path, n=6):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available, skipping preview")
        return
    x1, x2 = data["x1"], data["x2"]
    ext = [x1[0], x1[-1], x2[0], x2[-1]]
    n = min(n, mdata["masks"].shape[0])
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6))
    axes = np.atleast_2d(axes)
    for j in range(n):
        rho = data["fields"][mdata["source_index"][j], 0]
        vmin, vmax = np.percentile(rho, [1, 99])
        axes[0, j].imshow(rho.T, origin="lower", extent=ext, vmin=vmin, vmax=vmax)
        axes[0, j].set_title(str(mdata["runs"][j]), fontsize=8)
        shown = np.where(mdata["masks"][j], rho, np.nan)
        axes[1, j].imshow(shown.T, origin="lower", extent=ext, vmin=vmin, vmax=vmax)
        for ax in axes[:, j]:
            ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="w", lw=0.8))
            ax.set_xticks([]); ax.set_yticks([])
    axes[0, 0].set_ylabel("rho, z=0")
    axes[1, 0].set_ylabel("masked")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"Wrote preview {path}")


# --------------------------------------------------------------------------- #
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp-root", default="/home/zachlau/projects/europa/pluto-experiments")
    ap.add_argument("--experiments", nargs="+", default=["prior-343", "prior-test"])
    ap.add_argument("--mask", nargs="*", default=["prior-test"],
                    help="Experiments to build trajectory masks for (default: prior-test)")
    ap.add_argument("--output-dir", "-o", default="/home/zachlau/projects/europa/diffusion")
    ap.add_argument("--snapshot", type=int, default=5, help="VTK snapshot number (5 = final)")
    ap.add_argument("--z", type=float, default=0.0)
    ap.add_argument("--nearest", action="store_true",
                    help="Take the nearest x3 cell instead of interpolating to z exactly")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    ap.add_argument("--n-masks", type=int, default=5, help="Masked versions per test image")
    ap.add_argument("--n-lines", type=int, default=1, help="Trajectories per masked version")
    ap.add_argument("--thickness", type=int, default=3, help="Trajectory thickness in pixels")
    ap.add_argument("--point-radius", type=float, default=10.0,
                    help="Trajectory passes through a point within this many planet radii")
    ap.add_argument("--planet-radius", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    any_failed = False
    for exp in args.experiments:
        exp_dir = os.path.join(args.exp_root, exp)
        data, failed = extract_experiment(exp_dir, args.snapshot, args.z, args.nearest, args.workers)
        out = os.path.join(args.output_dir, f"{exp}.npz")
        np.savez(out, **data)
        print(f"Wrote {out}: fields {data['fields'].shape}", flush=True)
        if failed:
            any_failed = True
            with open(os.path.join(args.output_dir, f"{exp}-skipped.txt"), "w") as f:
                f.writelines(f"{n}\t{why}\n" for n, why in failed)

        if exp in args.mask:
            mdata = build_masks(data, args.n_masks, args.n_lines, args.thickness,
                                args.point_radius, args.planet_radius, args.seed)
            mout = os.path.join(args.output_dir, f"{exp}-masked.npz")
            np.savez_compressed(mout, **mdata)
            frac = mdata["masks"].mean()
            print(f"Wrote {mout}: {mdata['masks'].shape[0]} masks, "
                  f"mean observed fraction {frac:.4f}", flush=True)
            save_preview(data, mdata, os.path.join(args.output_dir, f"{exp}-masked-preview.png"))
    if any_failed:
        print("Some runs were skipped; see *-skipped.txt", file=sys.stderr)


if __name__ == "__main__":
    main()
