"""Print the flow prior's per-image cost (forward, and forward+backward) on this machine."""

from __future__ import annotations

import time

import torch

from data.flow_prior import load_flow_prior


def _time(fn, reps=3):
    fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.time()
    for _ in range(reps):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.time() - start) / reps


def main() -> None:
    t0 = time.time()
    prior = load_flow_prior()
    dev = next(prior.parameters()).device
    n_params = sum(p.numel() for p in prior.parameters())
    print(f"[timing] loaded prior ({n_params / 1e6:.1f}M params) on {dev} in {time.time() - t0:.1f}s", flush=True)
    if dev.type == "cuda":
        print(f"[timing] gpu {torch.cuda.get_device_name(dev)}, tf32 conv={torch.backends.cudnn.allow_tf32} "
              f"matmul={torch.backends.cuda.matmul.allow_tf32}", flush=True)
    for bs in (1, 4, 8):
        x = torch.randn(bs, 3, 256, 256, device=dev)
        with torch.no_grad():
            dt = _time(lambda: prior.velocity(x, 0.5))
        mem = torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else 0.0
        print(f"[timing] forward bs={bs}: {dt * 1000:.1f} ms/batch, {dt * 1000 / bs:.1f} ms/image, peak {mem:.1f} GB",
              flush=True)
    for bs in (2, 4):
        x = torch.randn(bs, 3, 256, 256, device=dev)

        def fwd_bwd():
            xg = x.clone().requires_grad_(True)
            with torch.enable_grad():
                v = prior.velocity(xg, 0.5)
                torch.autograd.grad(v.pow(2).sum(), xg)

        dt = _time(fwd_bwd)
        mem = torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else 0.0
        print(f"[timing] fwd+bwd bs={bs}: {dt * 1000 / bs:.1f} ms/image, peak {mem:.1f} GB", flush=True)
    # Sanity: the prior denoises a noisy public image toward the image.
    from data.celebahq256.images import load_public

    x0 = torch.from_numpy(load_public("dev")[:4]).to(dev) * 2 - 1
    gen = torch.Generator().manual_seed(0)
    for t in (0.9, 0.5, 0.2):
        eps = torch.randn(x0.shape, generator=gen).to(dev)
        xt = (1 - t) * x0 + t * eps
        with torch.no_grad():
            err = (prior.denoise(xt, t) - x0).pow(2).mean().item()
        print(f"[timing] sanity t={t}: denoiser MSE {err:.4f} vs x_t MSE {(xt - x0).pow(2).mean().item():.4f}",
              flush=True)


if __name__ == "__main__":
    main()
