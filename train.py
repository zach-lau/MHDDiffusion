"""
Train an unconditional EDM diffusion model on z = 0 MHD slices.

Data are standardised per channel (statistics from the training set), so sigma_data = 1.
Everything else follows EDM defaults: preconditioning, ln(sigma) ~ N(-1.2, 1.2^2),
loss weight (sigma^2 + sd^2)/(sigma sd)^2, EMA with half-life 500 kimg and ramp-up 0.05,
18-step Heun sampler with sigma in [0.002, 80], rho = 7.

Resumes automatically from <out-dir>/latest.pt.
"""
import argparse
import copy
import json
import os
import time

import numpy as np
import torch

from mhddiff.data import ChannelScaler, load_fields
from mhddiff.edm import EDMLoss, EDMPrecond, edm_sampler
from mhddiff.unet import UNet


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="/home/zachlau/projects/europa/diffusion")
    ap.add_argument("--train", default="prior-343.npz")
    ap.add_argument("--val", default="prior-test.npz")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-center", action="store_true",
                    help="Only rescale channels (by RMS), do not subtract the channel mean")
    # model
    ap.add_argument("--base-ch", type=int, default=64)
    ap.add_argument("--channel-mult", type=int, nargs="+", default=[1, 2, 4, 4])
    ap.add_argument("--dropout", type=float, default=0.1)
    # optimisation
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=32, help="Effective batch size per optimiser step")
    ap.add_argument("--accum", type=int, default=1,
                    help="Gradient accumulation: split each batch into this many micro-batches")
    ap.add_argument("--checkpoint", action="store_true",
                    help="Activation checkpointing in each ResBlock (less memory, ~30%% more compute)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=1000, help="Linear LR warm-up steps")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ema-halflife-kimg", type=float, default=500)
    ap.add_argument("--ema-rampup", type=float, default=0.05)
    ap.add_argument("--bf16", action="store_true", help="bf16 autocast for the UNet")
    # bookkeeping
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--n-preview", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def build_model(cfg, n_ch):
    net = UNet(in_ch=n_ch, base_ch=cfg["base_ch"], channel_mult=tuple(cfg["channel_mult"]),
               dropout=cfg["dropout"])
    return EDMPrecond(net, sigma_data=1.0)


@torch.no_grad()
def val_loss(model, loss_fn, val, sigmas, seed=1234):
    """EDM-weighted loss at fixed noise levels with fixed noise, so values are comparable."""
    model.eval()
    g = torch.Generator(device=val.device).manual_seed(seed)
    out = {}
    for s in sigmas:
        tot = 0.0
        for i in range(0, val.shape[0], 16):
            y = val[i:i + 16]
            n = torch.randn(y.shape, generator=g, device=y.device)
            sig = torch.full((y.shape[0],), s, device=y.device)
            tot += loss_fn(model, y, sig, n).mean(dim=(1, 2, 3)).sum().item()
        out[s] = tot / val.shape[0]
    return out


def save_preview(samples, real, path, channel_names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = samples.shape[0]
    C = samples.shape[1]
    fig, axes = plt.subplots(C, n + 1, figsize=(2.2 * (n + 1), 2.2 * C))
    for c in range(C):
        ref = real[0, c].T
        vmin, vmax = np.percentile(ref, [1, 99])
        axes[c, 0].imshow(ref, origin="lower", vmin=vmin, vmax=vmax)
        for j in range(n):
            axes[c, j + 1].imshow(samples[j, c].T, origin="lower", vmin=vmin, vmax=vmax)
        axes[c, 0].set_ylabel(str(channel_names[c]))
    axes[0, 0].set_title("real")
    for j in range(n):
        axes[0, j + 1].set_title(f"sample {j}")
    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    print(f"device: {device}", flush=True)

    # ---- data (whole set lives on the GPU: 343 x 7 x 250 x 250 fp32 ~ 0.6 GB)
    train_np, meta = load_fields(os.path.join(args.data_dir, args.train))
    val_np, _ = load_fields(os.path.join(args.data_dir, args.val))
    scaler = ChannelScaler.fit(train_np, center=not args.no_center)
    train = scaler.normalize(torch.from_numpy(train_np)).to(device)
    val = scaler.normalize(torch.from_numpy(val_np)).to(device)
    channels = meta["channels"]
    print(f"train {tuple(train.shape)}  val {tuple(val.shape)}", flush=True)
    for c, name in enumerate(channels):
        print(f"  {name:>4}: mean {scaler.mean[c]:+.4e}  std {scaler.std[c]:.4e}  "
              f"val std after scaling {val[:, c].std().item():.3f}", flush=True)

    # ---- model
    if args.batch % args.accum:
        raise ValueError("--batch must be divisible by --accum")
    cfg = {k: getattr(args, k) for k in ("base_ch", "channel_mult", "dropout")}
    model = build_model(cfg, train.shape[1]).to(device)
    model.net.checkpoint = args.checkpoint  # training-time only; not part of the saved cfg
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.999), eps=1e-8)
    loss_fn = EDMLoss(sigma_data=1.0)
    print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M", flush=True)

    step = 0
    ckpt_path = os.path.join(args.out_dir, "latest.pt")
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed from step {step}", flush=True)
    with open(os.path.join(args.out_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    val_sigmas = [0.01, 0.1, 0.5, 1.0, 2.0, 10.0]
    log_f = open(os.path.join(args.out_dir, "log.jsonl"), "a")

    def save(path):
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                    "step": step, "cfg": cfg, "scaler": scaler.state_dict(),
                    "channels": list(channels), "x1": meta["x1"], "x2": meta["x2"],
                    "args": vars(args)}, path)

    model.train()
    running, t0 = 0.0, time.time()
    while step < args.steps:
        idx = torch.randint(0, train.shape[0], (args.batch,), device=device)
        y = train[idx]
        for g in opt.param_groups:
            g["lr"] = args.lr * min(1.0, (step + 1) / max(args.warmup, 1))
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for y_mb in y.chunk(args.accum):
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                l_mb = loss_fn(model, y_mb).mean() / args.accum
            l_mb.backward()
            loss += l_mb.detach()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        opt.step()
        step += 1

        # EMA (EDM: half-life in images, ramped up early in training)
        nimg = step * args.batch
        halflife = args.ema_halflife_kimg * 1000
        if args.ema_rampup is not None:
            halflife = min(halflife, nimg * args.ema_rampup)
        beta = 0.5 ** (args.batch / max(halflife, 1e-8))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - beta)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)

        running += loss.item()
        if step % args.log_every == 0:
            dt = time.time() - t0
            msg = {"step": step, "loss": running / args.log_every, "lr": opt.param_groups[0]["lr"],
                   "it_per_s": args.log_every / dt}
            if device.type == "cuda":
                msg["max_mem_gb"] = torch.cuda.max_memory_allocated() / 1e9
            print(json.dumps(msg), flush=True)
            log_f.write(json.dumps(msg) + "\n"); log_f.flush()
            running, t0 = 0.0, time.time()

        if step % args.eval_every == 0 or step == args.steps:
            vl = val_loss(ema, loss_fn, val, val_sigmas)
            msg = {"step": step, "val_loss_ema": {str(k): v for k, v in vl.items()},
                   "val_loss_ema_mean": float(np.mean(list(vl.values())))}
            print(json.dumps(msg), flush=True)
            log_f.write(json.dumps(msg) + "\n"); log_f.flush()

            g = torch.Generator(device=device).manual_seed(0)
            lat = torch.randn((args.n_preview, *train.shape[1:]), generator=g, device=device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=args.bf16):
                samp = edm_sampler(ema, lat)
            samp = scaler.denormalize(samp).cpu().numpy()
            try:
                save_preview(samp, val_np[:1], os.path.join(args.out_dir, f"samples-{step:07d}.png"), channels)
            except ImportError:
                pass
            save(ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)
            model.train()

    save(os.path.join(args.out_dir, "final.pt"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
