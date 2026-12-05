"""
EDM (Karras et al. 2022, "Elucidating the Design Space of Diffusion-Based Generative
Models") preconditioning, training loss and deterministic Heun sampler, with the
paper's default hyperparameters.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class EDMPrecond(nn.Module):
    """D(x; sigma) = c_skip x + c_out F(c_in x; c_noise)   (EDM Table 1)."""

    def __init__(self, net, sigma_data=1.0):
        super().__init__()
        self.net = net
        self.sigma_data = sigma_data
        self.multiple = 2 ** (net.n_levels - 1)  # spatial size must divide by this

    def forward(self, x, sigma):
        sigma = sigma.to(torch.float32).reshape(-1, 1, 1, 1)
        sd = self.sigma_data
        c_skip = sd ** 2 / (sigma ** 2 + sd ** 2)
        c_out = sigma * sd / (sigma ** 2 + sd ** 2).sqrt()
        c_in = 1 / (sigma ** 2 + sd ** 2).sqrt()
        c_noise = sigma.log().flatten() / 4

        # reflect-pad up to a multiple of 2^(levels-1) (250 -> 252), crop afterwards
        H, W = x.shape[-2:]
        ph, pw = (-H) % self.multiple, (-W) % self.multiple
        xin = F.pad(c_in * x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2), mode="reflect")
        Fx = self.net(xin, c_noise)[..., ph // 2: ph // 2 + H, pw // 2: pw // 2 + W]
        return c_skip * x + c_out * Fx.to(torch.float32)


class EDMLoss:
    """ln(sigma) ~ N(P_mean, P_std^2), weight lambda = (sigma^2 + sd^2) / (sigma sd)^2."""

    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=1.0):
        self.P_mean, self.P_std, self.sigma_data = P_mean, P_std, sigma_data

    def weight(self, sigma):
        return (sigma ** 2 + self.sigma_data ** 2) / (sigma * self.sigma_data) ** 2

    def __call__(self, net, y, sigma=None, noise=None):
        if sigma is None:
            sigma = (torch.randn(y.shape[0], device=y.device) * self.P_std + self.P_mean).exp()
        if noise is None:
            noise = torch.randn_like(y)
        s = sigma.reshape(-1, 1, 1, 1)
        D = net(y + noise * s, sigma)
        return self.weight(s) * (D - y) ** 2  # per-element; caller reduces


def edm_sigma_steps(num_steps=18, sigma_min=0.002, sigma_max=80.0, rho=7.0, device="cpu"):
    i = torch.arange(num_steps, dtype=torch.float64, device=device)
    t = (sigma_max ** (1 / rho) + i / (num_steps - 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    return torch.cat([t, torch.zeros_like(t[:1])])  # t_N = 0


@torch.no_grad()
def edm_sampler(net, latents, num_steps=18, sigma_min=0.002, sigma_max=80.0, rho=7.0,
                S_churn=0.0, S_min=0.0, S_max=float("inf"), S_noise=1.0):
    """EDM Algorithm 2 (Heun, 2nd order). Defaults are deterministic (S_churn=0)."""
    t_steps = edm_sigma_steps(num_steps, sigma_min, sigma_max, rho, latents.device)
    x_next = latents.to(torch.float64) * t_steps[0]
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        x_cur = x_next
        gamma = min(S_churn / num_steps, np.sqrt(2) - 1) if S_min <= t_cur <= S_max else 0
        t_hat = t_cur + gamma * t_cur
        x_hat = x_cur + (t_hat ** 2 - t_cur ** 2).sqrt() * S_noise * torch.randn_like(x_cur)

        d_cur = (x_hat - net(x_hat.float(), t_hat.expand(x_hat.shape[0])).double()) / t_hat
        x_next = x_hat + (t_next - t_hat) * d_cur
        if i < num_steps - 1:
            d_prime = (x_next - net(x_next.float(), t_next.expand(x_next.shape[0])).double()) / t_next
            x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)
    return x_next.float()


@torch.no_grad()
def edm_repaint_sampler(net, latents, known, mask, num_steps=18, U=10,
                        sigma_min=0.002, sigma_max=80.0, rho=7.0):
    """RePaint (Lugmayr et al. 2022) on top of the deterministic EDM Heun sampler.

    known : (B, C, H, W) observed values (normalised units); only used where mask == 1
    mask  : (B, C, H, W) 1 = observed, 0 = to be generated (per channel and pixel)
    U     : resampling iterations per step. After each step sigma_cur -> sigma_next the
            observed entries are replaced by known + sigma_next * eps; for u < U - 1 the
            result is re-noised back to sigma_cur and the step is repeated.
    """
    t_steps = edm_sigma_steps(num_steps, sigma_min, sigma_max, rho, latents.device)
    known = known.to(torch.float64)
    mask = mask.to(torch.float64)
    B = latents.shape[0]

    def denoise(x, t):
        return net(x.float(), t.expand(B)).double()

    def heun_step(x, t_cur, t_next, last):
        d_cur = (x - denoise(x, t_cur)) / t_cur
        x_next = x + (t_next - t_cur) * d_cur
        if not last:
            d_prime = (x_next - denoise(x_next, t_next)) / t_next
            x_next = x + (t_next - t_cur) * (0.5 * d_cur + 0.5 * d_prime)
        return x_next

    def paste_known(x, t):
        return mask * (known + t * torch.randn_like(x)) + (1 - mask) * x

    x = paste_known(latents.to(torch.float64) * t_steps[0], t_steps[0])
    for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
        last = i == num_steps - 1
        for u in range(U):
            x_next = paste_known(heun_step(x, t_cur, t_next, last), t_next)
            if u < U - 1:  # jump back up to sigma_cur and redo the step
                x = x_next + (t_cur ** 2 - t_next ** 2).sqrt() * torch.randn_like(x_next)
        x = x_next
    return x.float()
