"""Visible development (train-slice) evaluator for 256x256 face box-inpainting.

Same interface, metrics and failure rules as the held-out test, on the 100
public ``dev`` images of ``data/celebahq256/public_celebahq256.npz`` with box
masks and observation noise drawn from fixed public seeds. Every method on disk
is a directory ``outputs/<name>/`` with a ``solve.sh``. The evaluator owns the
clean images, the masks, the noise, the instance count and the metrics. It hands each solver
only the noisy measurements, the masks and the noise level, runs it, and
recomputes every scored number from the returned reconstructions. Nothing a
method writes besides its reconstructions is read.

A run is scored as failed (every metric set to its worst attainable value)
when the solver exits non-zero, writes no / an unreadable / a misshapen
prediction array, returns non-finite or out-of-range pixels, or violates the
measurement-consistency constraint on any instance (mean squared residual on
the observed pixels above ``DATA_MSE_MAX``).

Usage: ``bash scripts/evaluate_train.sh`` (scores every method on disk), or
``bash scripts/evaluate_train.sh --runs outputs/<name> ...`` for a subset;
``--limit K`` scores only the first K instances (quick development checks).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SLICE = "train"
EXPERIMENT = "celebahq256_box_inpainting"
IMAGE_SIZE = 256
NOISE_STD = 0.005  # 0.5% of the [0, 1] intensity range, as in the paper
# Measurement consistency: per-instance mean squared residual between the
# reconstruction and the noisy measurements on observed pixels. The clean
# image itself sits at NOISE_STD**2 = 2.5e-5; the limit is four times that.
DATA_MSE_MAX = 1e-4
PRED_MIN, PRED_MAX = -0.1, 1.1
PSNR_MSE_FLOOR = 1e-10  # caps PSNR at 100 dB so the score file stays finite
SCORED_METRICS = ("lpips", "hole_fid", "ssim", "psnr")
# FID has no finite upper bound; a failed run gets this value, far above the
# FID of any valid reconstruction (even mid-grey holes stay well below it).
FID_FAILED = 1000.0

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PUBLIC_FILE = REPO_ROOT / "data" / "celebahq256" / "public_celebahq256.npz"
DEV_MASK_SEED = 20250603
DEV_NOISE_SEED = 20250604
BOX_MIN, BOX_MAX, MARGIN = 112, 160, 16
LPIPS_LIN_FILE = HERE / "lpips_alex_v0.1.pth"
LPIPS_LIN_SHA256 = "df73285e35b22355a2df87cdb6b70b343713b667eddbda73e1977e0c860835c0"
ALEXNET_FILE = REPO_ROOT / "data" / "downloads" / "torch_hub" / "checkpoints" / "alexnet-owt-7be5be79.pth"
ALEXNET_SHA256 = "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02"
INCEPTION_FILE = REPO_ROOT / "data" / "downloads" / "torch_hub" / "checkpoints" / "inception_v3_google-0cc3c7bd.pth"
INCEPTION_SHA256 = "0cc3c7bd75056d25e46cba549dc184522069b81e9787eff6df84f397bd52a5ef"


# --------------------------------------------------------------------------- instances


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _decode_png_bank(data: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    from PIL import Image

    raw = np.asarray(data, dtype=np.uint8).tobytes()
    out = []
    for i in range(len(offsets) - 1):
        img = Image.open(io.BytesIO(raw[int(offsets[i]):int(offsets[i + 1])])).convert("RGB")
        arr = np.asarray(img, dtype=np.uint8)
        if arr.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
            raise RuntimeError(f"dev image {i} has shape {arr.shape}")
        out.append(arr)
    return np.stack(out).transpose(0, 3, 1, 2)


def boxes_to_masks(boxes: np.ndarray) -> np.ndarray:
    """(N, 4) boxes (top, left, height, width) -> bool (N, 1, H, W), True = observed."""
    masks = np.ones((boxes.shape[0], 1, IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
    for i, (top, left, h, w) in enumerate(np.asarray(boxes, dtype=np.int64)):
        masks[i, :, top:top + h, left:left + w] = False
    return masks


def draw_boxes(rng: np.random.Generator, n: int) -> np.ndarray:
    """Box masks of 112-160 px per side (about a third of the image) inside a 16 px margin."""
    boxes = np.zeros((n, 4), dtype=np.int64)
    for i in range(n):
        h = int(rng.integers(BOX_MIN, BOX_MAX + 1))
        w = int(rng.integers(BOX_MIN, BOX_MAX + 1))
        top = int(rng.integers(MARGIN, IMAGE_SIZE - MARGIN - h + 1))
        left = int(rng.integers(MARGIN, IMAGE_SIZE - MARGIN - w + 1))
        boxes[i] = (top, left, h, w)
    return boxes


def load_instances(limit: int | None = None):
    """Return (targets float64 [0,1], measurements float32, masks bool) for the dev slice."""
    with np.load(PUBLIC_FILE, allow_pickle=False) as data:
        targets_u8 = _decode_png_bank(data["dev_png"], data["dev_offsets"])
    n_all = targets_u8.shape[0]
    boxes = draw_boxes(np.random.default_rng(DEV_MASK_SEED), n_all)
    targets = targets_u8.astype(np.float64) / 255.0
    masks = boxes_to_masks(boxes)
    rng = np.random.default_rng(DEV_NOISE_SEED)
    noise = rng.standard_normal(targets.shape, dtype=np.float32) * np.float32(NOISE_STD)
    measurements = ((targets.astype(np.float32) + noise) * masks).astype(np.float32)
    if limit is not None:
        targets, measurements, masks = targets[:limit], measurements[:limit], masks[:limit]
    return targets, measurements, masks


# --------------------------------------------------------------------------- metrics


class _LpipsAlex(torch.nn.Module):
    """LPIPS v0.1 with the AlexNet backbone (Zhang et al. 2018), weights pinned by hash."""

    def __init__(self):
        super().__init__()
        import torchvision

        for path, digest in ((ALEXNET_FILE, ALEXNET_SHA256), (LPIPS_LIN_FILE, LPIPS_LIN_SHA256)):
            if not path.is_file():
                raise RuntimeError(f"missing LPIPS weights {path} (run scripts/download.sh)")
            if _sha256(path) != digest:
                raise RuntimeError(f"LPIPS weights {path} do not match the pinned SHA-256")
        alex = torch.load(ALEXNET_FILE, map_location="cpu", weights_only=True)
        features = torchvision.models.alexnet(weights=None).features
        features.load_state_dict({k[len("features."):]: v for k, v in alex.items() if k.startswith("features.")})
        self.slices = torch.nn.ModuleList([features[0:2], features[2:5], features[5:8], features[8:10], features[10:12]])
        try:
            lin = torch.load(LPIPS_LIN_FILE, map_location="cpu", weights_only=True)
        except Exception:  # legacy (non-zip) pickle; the file is pinned by SHA-256 above
            lin = torch.load(LPIPS_LIN_FILE, map_location="cpu", weights_only=False)
        self.lins = [lin[f"lin{i}.model.1.weight"].float() for i in range(5)]
        self.register_buffer("shift", torch.tensor([-0.030, -0.088, -0.188]).view(1, 3, 1, 1))
        self.register_buffer("scale", torch.tensor([0.458, 0.448, 0.450]).view(1, 3, 1, 1))
        self.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    def worst_value(self) -> float:
        # Features are post-ReLU (non-negative) and unit-normalised per location, so
        # sum_c w_c (a_c - b_c)^2 <= 2 max_c w_c at every location and layer.
        return float(sum(2.0 * float(w.max().clamp_min(0)) for w in self.lins))

    @torch.no_grad()
    def forward(self, x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
        """Per-image LPIPS for images in [0, 1]."""
        h0 = ((2 * x0 - 1) - self.shift) / self.scale
        h1 = ((2 * x1 - 1) - self.shift) / self.scale
        total = torch.zeros(x0.shape[0], dtype=torch.float64, device=x0.device)
        for sl, w in zip(self.slices, self.lins):
            h0, h1 = sl(h0), sl(h1)
            n0 = h0 / (h0.pow(2).sum(dim=1, keepdim=True).sqrt() + 1e-10)
            n1 = h1 / (h1.pow(2).sum(dim=1, keepdim=True).sqrt() + 1e-10)
            d = (n0 - n1).pow(2) * w.to(n0.device).view(1, -1, 1, 1)
            total += d.sum(dim=1).mean(dim=(1, 2)).double()
        return total


class _InceptionPool(torch.nn.Module):
    """InceptionV3 (ImageNet weights, pinned by hash) 2048-d pool features for FID."""

    def __init__(self):
        super().__init__()
        import torchvision

        if not INCEPTION_FILE.is_file():
            raise RuntimeError(f"missing Inception weights {INCEPTION_FILE} (run scripts/download.sh)")
        if _sha256(INCEPTION_FILE) != INCEPTION_SHA256:
            raise RuntimeError(f"Inception weights {INCEPTION_FILE} do not match the pinned SHA-256")
        net = torchvision.models.inception_v3(weights=None, aux_logits=True, transform_input=False,
                                              init_weights=False)
        net.load_state_dict(torch.load(INCEPTION_FILE, map_location="cpu", weights_only=True))
        net.fc = torch.nn.Identity()
        self.net = net.eval()
        for p in self.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, crops: list) -> torch.Tensor:
        """Features of a list of (3, h, w) crops in [0, 1], each resized to 299x299."""
        x = torch.stack([F.interpolate(c[None].float(), size=(299, 299), mode="bilinear", align_corners=False,
                                       antialias=True)[0] for c in crops])
        return self.net(2.0 * x - 1.0).double()


def hole_crops(x: torch.Tensor, boxes: np.ndarray) -> list:
    return [x[i, :, int(b[0]):int(b[0] + b[2]), int(b[1]):int(b[1] + b[3])] for i, b in enumerate(boxes)]


def frechet_distance(f1: torch.Tensor, f2: torch.Tensor) -> float:
    f1, f2 = f1.double().cpu(), f2.double().cpu()
    mu1, mu2 = f1.mean(dim=0), f2.mean(dim=0)
    s1, s2 = torch.cov(f1.T), torch.cov(f2.T)
    e1, v1 = torch.linalg.eigh(s1)
    sq1 = (v1 * e1.clamp_min(0).sqrt()) @ v1.T
    mid = sq1 @ s2 @ sq1
    ev = torch.linalg.eigvalsh((mid + mid.T) / 2).clamp_min(0)
    return float((mu1 - mu2).pow(2).sum() + s1.trace() + s2.trace() - 2.0 * ev.sqrt().sum())


def mask_boxes(masks: np.ndarray) -> np.ndarray:
    """Bounding box (top, left, height, width) of each instance's unobserved region."""
    boxes = np.zeros((masks.shape[0], 4), dtype=np.int64)
    for i in range(masks.shape[0]):
        hole = ~masks[i, 0]
        rows, cols = np.nonzero(hole.any(axis=1))[0], np.nonzero(hole.any(axis=0))[0]
        boxes[i] = (rows.min(), cols.min(), rows.max() - rows.min() + 1, cols.max() - cols.min() + 1)
    return boxes


def _gaussian_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(size, dtype=torch.float64) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def _ssim_per_image(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """SSIM (Wang et al. 2004): 11x11 Gaussian window, sigma 1.5, data range 1, channel mean."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ch = x.shape[1]
    g = _gaussian_window().to(x)
    wx = g.view(1, 1, 1, -1).repeat(ch, 1, 1, 1)
    wy = g.view(1, 1, -1, 1).repeat(ch, 1, 1, 1)

    def filt(z):
        return F.conv2d(F.conv2d(z, wx, groups=ch), wy, groups=ch)

    mu_x, mu_y = filt(x), filt(y)
    sxx = filt(x * x) - mu_x ** 2
    syy = filt(y * y) - mu_y ** 2
    sxy = filt(x * y) - mu_x * mu_y
    cs = (2 * sxy + c2) / (sxx + syy + c2)
    s = ((2 * mu_x * mu_y + c1) / (mu_x ** 2 + mu_y ** 2 + c1)) * cs
    return s.flatten(2).mean(dim=2).mean(dim=1)


def _psnr_per_image(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    mse = (x - y).pow(2).flatten(1).mean(dim=1).clamp_min(PSNR_MSE_FLOOR)
    return 10.0 * torch.log10(1.0 / mse)


def failed_metrics(lpips_worst: float) -> dict:
    # Worst attainable values for a valid run: quality metrics are computed on
    # reconstructions clipped to [0, 1], so PSNR >= 0 dB and SSIM >= -1.
    return {"lpips": lpips_worst, "hole_fid": FID_FAILED, "ssim": -1.0, "psnr": 0.0, "data_mse": 1.0}


def score_predictions(raw, targets, measurements, masks, lpips_net, inception, target_feats, device,
                      batch: int = 25):
    """Return (metrics, per_instance, raw_metrics, failure_reason)."""
    n = targets.shape[0]
    shape = (n, 3, IMAGE_SIZE, IMAGE_SIZE)
    if not isinstance(raw, np.ndarray):
        return None, None, None, f"predictions are not a plain array ({type(raw).__name__})"
    if raw.dtype.kind != "f":
        return None, None, None, f"predictions must be a float array, got dtype {raw.dtype}"
    if raw.shape != shape:
        return None, None, None, f"predictions have shape {tuple(raw.shape)}, expected {shape}"
    if not np.isfinite(raw).all():
        return None, None, None, "predictions contain NaN or infinite values"
    lo, hi = float(raw.min()), float(raw.max())
    if lo < PRED_MIN or hi > PRED_MAX:
        return None, None, None, f"predictions outside the valid pixel range [{PRED_MIN}, {PRED_MAX}] (min {lo:.4g}, max {hi:.4g})"

    per = {k: [] for k in ("lpips", "ssim", "psnr", "data_mse")}
    boxes = mask_boxes(masks)
    feats = []
    for s in range(0, n, batch):
        e = min(n, s + batch)
        p = torch.from_numpy(raw[s:e].astype(np.float64)).to(device)
        y = torch.from_numpy(measurements[s:e].astype(np.float64)).to(device)
        m = torch.from_numpy(masks[s:e]).to(device).to(torch.float64)
        t = torch.from_numpy(targets[s:e]).to(device)
        resid = ((p - y) * m).pow(2).sum(dim=(1, 2, 3)) / (3.0 * m.sum(dim=(1, 2, 3)))
        pc = p.clamp(0.0, 1.0)
        per["data_mse"].append(resid.cpu())
        per["psnr"].append(_psnr_per_image(pc, t).cpu())
        per["ssim"].append(_ssim_per_image(pc, t).cpu())
        per["lpips"].append(lpips_net(pc.float(), t.float()).cpu())
        feats.append(inception(hole_crops(pc, boxes[s:e])).cpu())
    per_instance = {k: torch.cat(v).numpy().astype(np.float64) for k, v in per.items()}
    metrics = {k: float(np.mean(v)) for k, v in per_instance.items()}
    metrics["hole_fid"] = frechet_distance(torch.cat(feats), target_feats)
    if not all(math.isfinite(v) for v in metrics.values()):
        return None, None, metrics, "a metric evaluated to a non-finite value"
    worst = float(per_instance["data_mse"].max())
    if worst > DATA_MSE_MAX:
        bad = int((per_instance["data_mse"] > DATA_MSE_MAX).sum())
        return None, None, metrics, (f"measurement consistency violated on {bad}/{n} instances "
                                     f"(max data_mse {worst:.3g} > {DATA_MSE_MAX:g})")
    return metrics, per_instance, metrics, None


# --------------------------------------------------------------------------- solver runs


def discover_methods(root: Path) -> list[tuple[str, Path]]:
    if not root.is_dir():
        return []
    found = []
    for path in sorted(root.iterdir()):
        if path.name.startswith((".", "_")) or not path.is_dir():
            continue
        if (path / "solve.sh").is_file():
            found.append((path.name, path))
    return found


def run_solver(method_dir: Path, measurements, masks, log_path: Path, tmp_root: Path):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"inpaint_{SLICE}_", dir=tmp_root) as tmp:
        inp = Path(tmp) / "inputs.npz"
        out = Path(tmp) / "predictions.npy"
        with open(inp, "wb") as f:
            np.savez(f, measurements=measurements.astype(np.float32), mask=masks.astype(bool),
                     noise_std=np.asarray(NOISE_STD, dtype=np.float32))
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{REPO_ROOT}:{env.get('PYTHONPATH', '')}".rstrip(":")
        cmd = ["bash", str(method_dir / "solve.sh"), str(inp), str(out)]
        with open(log_path, "w") as log:
            proc = subprocess.run(cmd, cwd=REPO_ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        if proc.returncode != 0:
            return None, f"solver exited with code {proc.returncode} (see {log_path})"
        if not out.is_file():
            return None, "solver wrote no predictions file"
        try:
            loaded = np.load(out, allow_pickle=False)
        except Exception as exc:  # noqa: BLE001 - any unreadable file is a failed run
            return None, f"unreadable predictions file: {exc}"
        if not isinstance(loaded, np.ndarray):
            if hasattr(loaded, "close"):
                loaded.close()
            return None, "predictions file is not a single .npy array"
        return np.array(loaded, copy=True), None


# --------------------------------------------------------------------------- main


def _write(out: Path, results: dict, meta: dict) -> None:
    payload = {"_metadata": meta, "experiments": {EXPERIMENT: {"_metadata": meta, "results": results}}}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "scoring" / "scores_train.json")
    parser.add_argument("--outputs-root", type=Path, default=REPO_ROOT / "outputs")
    parser.add_argument("--runs", type=Path, nargs="*", default=None,
                        help="method directories to score (default: every outputs/<name>/solve.sh)")
    parser.add_argument("--limit", type=int, default=None, help="score only the first K dev instances")
    parser.add_argument("--log-dir", type=Path, default=REPO_ROOT / "logs" / "eval_train")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    targets, measurements, masks = load_instances(args.limit)
    if args.runs:
        methods = [(p.resolve().name, p.resolve()) for p in args.runs if (p / "solve.sh").is_file()]
        missing = [str(p) for p in args.runs if not (p / "solve.sh").is_file()]
        if missing:
            raise SystemExit(f"no solve.sh in: {', '.join(missing)}")
    else:
        methods = discover_methods(args.outputs_root)
    if not methods:
        raise SystemExit(f"No methods found: expected {args.outputs_root}/<name>/solve.sh")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_net = _LpipsAlex().to(device)
    inception = _InceptionPool().to(device)
    failed = failed_metrics(lpips_net.worst_value())
    boxes = mask_boxes(masks)
    target_feats = torch.cat([inception(hole_crops(torch.from_numpy(targets[s:s + 25]).to(device), boxes[s:s + 25])).cpu()
                              for s in range(0, targets.shape[0], 25)])

    results: dict[str, dict] = {}
    failures: dict[str, dict] = {}
    details: dict[str, dict] = {}
    meta = {
        "slice": SLICE,
        "num_instances": int(targets.shape[0]),
        "noise_std": NOISE_STD,
        "data_mse_max": DATA_MSE_MAX,
        "failed_metric_values": failed,
        "failures": failures,
        "pending": [name for name, _ in methods],
    }
    tmp_root = REPO_ROOT / "tmp" / "eval_runs"
    for name, method_dir in methods:
        start = time.time()
        raw, reason = run_solver(method_dir, measurements, masks, args.log_dir / f"{name}.log", tmp_root)
        raw_metrics = None
        if reason is None:
            metrics, per_instance, raw_metrics, reason = score_predictions(
                raw, targets, measurements, masks, lpips_net, inception, target_feats, device)
        del raw
        meta["pending"].remove(name)
        if reason is not None:
            results[name] = dict(failed)
            failures[name] = {"reason": reason}
            if raw_metrics is not None:
                failures[name]["unscored_raw_metrics"] = {
                    k: (v if math.isfinite(v) else str(v)) for k, v in raw_metrics.items()}
            print(f"[{SLICE}] {name}: FAILED ({reason}) [{time.time() - start:.1f}s]", flush=True)
        else:
            results[name] = metrics
            details[name] = {k: [round(float(v), 6) for v in vals] for k, vals in per_instance.items()}
            shown = ", ".join(f"{k}={metrics[k]:.4f}" for k in SCORED_METRICS)
            print(f"[{SLICE}] {name}: {shown}, data_mse={metrics['data_mse']:.3g} [{time.time() - start:.1f}s]",
                  flush=True)
        _write(args.out, results, meta)
    meta.pop("pending")
    _write(args.out, results, meta)
    args.log_dir.mkdir(parents=True, exist_ok=True)
    (args.log_dir / "details.json").write_text(json.dumps(details, allow_nan=False))
    print(args.out.read_text())


if __name__ == "__main__":
    main()
