"""
Conditional sampling with RePaint on top of a trained (unconditional) EDM model.

Two experiments on the test set:
  1. Trajectories: take masks from <test>-masked.npz (first mask of the first
     --n-traj distinct test images), observe all 7 channels on the 3-pixel line,
     and generate the rest of the plane.
  2. Missing channels: for one test image, hide a channel or a group of channels and
     generate it from the rest. Each --missing entry is one experiment: a channel name,
     a comma-separated group (e.g. vx1,vx2,vx3), or the shorthands "v" (all velocity)
     and "B" (all magnetic field). Default: rho, vx2 (= v_y), Bx3 (= B_z).

Each case gets --n-samples samples. Writes an .npz with samples/truth/masks (physical
units) and PNG figures, and prints RMSE on the hidden entries.
"""
import argparse
import json
import os

import numpy as np
import torch

from mhddiff.data import ChannelScaler, load_fields
from mhddiff.edm import edm_repaint_sampler
from train import build_model


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data-dir", default="/home/zachlau/projects/europa/diffusion")
    ap.add_argument("--test", default="prior-test")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-traj", type=int, default=3)
    ap.add_argument("--missing", nargs="+", default=["rho", "vx2", "Bx3"],
                    help="Infill experiments: channel, comma-separated group, or 'v' / 'B'")
    ap.add_argument("--skip-trajectory", action="store_true", help="Only run the infill experiments")
    ap.add_argument("--infill-index", type=int, default=0, help="Test image used for infilling")
    ap.add_argument("--n-samples", type=int, default=3)
    ap.add_argument("--steps", type=int, default=18)
    ap.add_argument("--U", type=int, default=10, help="RePaint resampling iterations per step")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def run(model, known, mask, args, device):
    """known, mask: (K, C, H, W) normalised; returns (K, n_samples, C, H, W) normalised."""
    K, n = known.shape[0], args.n_samples
    kn = known.repeat_interleave(n, dim=0).to(device)
    mk = mask.repeat_interleave(n, dim=0).to(device)
    lat = torch.randn(kn.shape, device=device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
        x = edm_repaint_sampler(model, lat, kn, mk, num_steps=args.steps, U=args.U)
    return x.cpu().reshape(K, n, *known.shape[1:])


def hidden_rmse(samples, truth, mask):
    """Per-channel RMSE over hidden entries. samples (K,n,C,H,W), truth (K,C,H,W), mask (K,C,H,W)."""
    hid = (1 - mask)[:, None]
    se = ((samples - truth[:, None]) ** 2 * hid).sum(dim=(0, 1, 3, 4))
    cnt = hid.expand_as(samples).sum(dim=(0, 1, 3, 4))
    return torch.where(cnt > 0, (se / cnt.clamp(min=1)).sqrt(), torch.full_like(se, float("nan")))


def plot_trajectory(path, truth, mask2d, samples, x1, x2, channels, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C, n = truth.shape[0], samples.shape[0]
    ext = [x1[0], x1[-1], x2[0], x2[-1]]
    fig, axes = plt.subplots(C, n + 2, figsize=(2.3 * (n + 2), 2.2 * C))
    for c in range(C):
        vmin, vmax = np.percentile(truth[c], [1, 99])
        kw = dict(origin="lower", extent=ext, vmin=vmin, vmax=vmax)
        axes[c, 0].imshow(truth[c].T, **kw)
        axes[c, 1].imshow(np.where(mask2d, truth[c], np.nan).T, **kw)
        for j in range(n):
            axes[c, j + 2].imshow(samples[j, c].T, **kw)
        axes[c, 0].set_ylabel(str(channels[c]))
    for j, t in enumerate(["truth", "observed"] + [f"sample {k}" for k in range(n)]):
        axes[0, j].set_title(t)
    for ax in axes.flat:
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="w", lw=0.6))
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=80)
    plt.close(fig)


def plot_infill(path, truth, samples, rows, x1, x2, channels, title):
    """rows: list of (experiment k, channel c, experiment label), one figure row each."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = samples.shape[1]
    R = len(rows)
    ext = [x1[0], x1[-1], x2[0], x2[-1]]
    fig, axes = plt.subplots(R, n + 2, figsize=(2.6 * (n + 2), 2.5 * R), squeeze=False)
    for r, (k, c, label) in enumerate(rows):
        t = truth[c]
        vmin, vmax = np.percentile(t, [1, 99])
        kw = dict(origin="lower", extent=ext, vmin=vmin, vmax=vmax)
        axes[r, 0].imshow(t.T, **kw)
        for j in range(n):
            axes[r, j + 1].imshow(samples[k, j, c].T, **kw)
        err = np.abs(samples[k, :, c].mean(0) - t)
        im = axes[r, n + 1].imshow(err.T, origin="lower", extent=ext, cmap="magma")
        fig.colorbar(im, ax=axes[r, n + 1], fraction=0.046)
        axes[r, 0].set_ylabel(f"{channels[c]}\n(missing {label})")
    for j, t in enumerate(["truth"] + [f"sample {k}" for k in range(n)] + ["|sample mean - truth|"]):
        axes[0, j].set_title(t)
    for ax in axes.flat:
        ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="w", lw=0.6))
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    model = build_model(ck["cfg"], len(ck["channels"])).to(device)
    model.load_state_dict(ck["ema"])
    model.eval()
    scaler = ChannelScaler.from_state_dict(ck["scaler"])
    channels = [str(c) for c in ck["channels"]]
    x1, x2 = np.asarray(ck["x1"]), np.asarray(ck["x2"])
    print(f"checkpoint step {ck['step']}, RePaint with {args.steps} steps x U={args.U}", flush=True)

    test_np, _ = load_fields(os.path.join(args.data_dir, f"{args.test}.npz"))
    test = scaler.normalize(torch.from_numpy(test_np))  # (N, C, H, W) normalised
    results, out = {}, {}

    if not args.skip_trajectory:
        run_trajectories(model, scaler, test, test_np, channels, x1, x2, args, device, results, out)
    run_infill(model, scaler, test, test_np, channels, x1, x2, args, device, results, out)

    np.savez(os.path.join(args.out_dir, "conditional_samples.npz"), channels=np.array(channels),
             x1=x1, x2=x2, step=ck["step"], U=args.U, steps=args.steps, **out)
    with open(os.path.join(args.out_dir, "rmse.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("RMSE on hidden entries (normalised units; 1.0 = one training std):")
    print(json.dumps(results, indent=2))
    print(f"wrote results to {args.out_dir}")


ALIASES = {"v": "vx1,vx2,vx3", "B": "Bx1,Bx2,Bx3"}


def parse_missing(spec, channels):
    names = ALIASES.get(spec, spec).split(",")
    for nm in names:
        if nm not in channels:
            raise ValueError(f"unknown channel {nm!r} in --missing {spec!r}; channels are {channels}")
    return spec, [channels.index(nm) for nm in names]


def run_trajectories(model, scaler, test, test_np, channels, x1, x2, args, device, results, out):
    C = test.shape[1]
    md = np.load(os.path.join(args.data_dir, f"{args.test}-masked.npz"))
    src = md["source_index"]
    _, first = np.unique(src, return_index=True)
    mask_idx = np.sort(first)[: args.n_traj]
    src_idx = src[mask_idx]
    masks2d = torch.from_numpy(md["masks"][mask_idx]).float()        # (K, H, W)
    mask = masks2d[:, None].expand(-1, C, -1, -1).contiguous()       # all channels on the line
    truth = test[src_idx]
    samp = run(model, truth * mask, mask, args, device)
    results["trajectory_rmse_normalised"] = dict(zip(channels, hidden_rmse(samp, truth, mask).tolist()))

    samp_phys = scaler.denormalize(samp.flatten(0, 1)).reshape(samp.shape).numpy()
    truth_phys = test_np[src_idx]
    for k in range(len(mask_idx)):
        plot_trajectory(os.path.join(args.out_dir, f"trajectory-{k}.png"), truth_phys[k],
                        masks2d[k].numpy().astype(bool), samp_phys[k], x1, x2, channels,
                        f"{md['runs'][mask_idx[k]]} (mask {mask_idx[k]}), U={args.U}, {args.steps} steps")
    out.update(traj_samples=samp_phys, traj_truth=truth_phys, traj_masks=masks2d.numpy().astype(bool),
               traj_mask_index=mask_idx, traj_source_index=src_idx)


def run_infill(model, scaler, test, test_np, channels, x1, x2, args, device, results, out):
    experiments = [parse_missing(s, channels) for s in args.missing]
    K = len(experiments)
    truth = test[args.infill_index: args.infill_index + 1].expand(K, -1, -1, -1).contiguous()
    mask = torch.ones_like(truth)
    for k, (_, idx) in enumerate(experiments):
        mask[k, idx] = 0
    samp = run(model, truth * mask, mask, args, device)

    results["infill_rmse_normalised"] = {}
    rows = []
    for k, (label, idx) in enumerate(experiments):
        rm = hidden_rmse(samp[k:k + 1], truth[k:k + 1], mask[k:k + 1])
        results["infill_rmse_normalised"][label] = {channels[c]: rm[c].item() for c in idx}
        rows += [(k, c, label) for c in idx]

    samp_phys = scaler.denormalize(samp.flatten(0, 1)).reshape(samp.shape).numpy()
    plot_infill(os.path.join(args.out_dir, "infill.png"), test_np[args.infill_index], samp_phys,
                rows, x1, x2, channels, f"test image {args.infill_index}, U={args.U}, {args.steps} steps")
    out.update(infill_samples=samp_phys, infill_truth=test_np[args.infill_index],
               infill_missing=np.array(args.missing), infill_masks=mask.numpy().astype(bool),
               infill_index=args.infill_index)


if __name__ == "__main__":
    main()
