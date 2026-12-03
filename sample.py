"""Draw samples from a trained checkpoint (EMA weights) with the EDM Heun sampler."""
import argparse

import numpy as np
import torch

from mhddiff.data import ChannelScaler
from mhddiff.edm import edm_sampler
from train import build_model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True, help="Output .npz")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--steps", type=int, default=18)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--S-churn", type=float, default=0.0, help="EDM stochasticity (0 = deterministic)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    C = len(ck["channels"])
    H, W = len(ck["x1"]), len(ck["x2"])
    model = build_model(ck["cfg"], C).to(device)
    model.load_state_dict(ck["ema"])
    model.eval()
    scaler = ChannelScaler.from_state_dict(ck["scaler"])

    g = torch.Generator(device=device).manual_seed(args.seed)
    out = []
    for i in range(0, args.n, args.batch):
        b = min(args.batch, args.n - i)
        lat = torch.randn((b, C, H, W), generator=g, device=device)
        x = edm_sampler(model, lat, num_steps=args.steps, S_churn=args.S_churn)
        out.append(scaler.denormalize(x).cpu().numpy())
        print(f"{i + b}/{args.n}", flush=True)
    np.savez(args.out, fields=np.concatenate(out), channels=np.array(ck["channels"]),
             x1=ck["x1"], x2=ck["x2"], step=ck["step"])
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
