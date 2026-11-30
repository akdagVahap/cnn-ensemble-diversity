"""Inference latency benchmark: single model vs. sequential 3-model ensemble.

SPEC 6.3 / ROADMAP T3.2, T3.3, T3.5. Owner: Member 3.
Protocol: docs/timing_protocol.md

Usage:
  python benchmark/benchmark_latency.py                       # untrained weights (timing is weight-independent)
  python benchmark/benchmark_latency.py --checkpoint-dir checkpoints   # final run with A1..A3, B1..B3 .pt files
"""
import argparse
import json
import platform
import statistics
import time
from datetime import datetime
from pathlib import Path

import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from model import CNN  # shared architecture (Member 1, SPEC 8.1)

N_TEST = 10_000
ENSEMBLES = {"A": ["A1", "A2", "A3"], "B": ["B1", "B2", "B3"]}


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def predict(models, x, batch_size):
    """Sequential ensemble: each batch goes through every model in turn, softmax probs are averaged.
    With one model this is the single-model pipeline (same code path, fair comparison)."""
    preds = []
    for i in range(0, len(x), batch_size):
        xb = x[i:i + batch_size]
        probs = torch.stack([m(xb).softmax(dim=1) for m in models]).mean(dim=0)
        preds.append(probs.argmax(dim=1))
    return torch.cat(preds)


def time_pipeline(models, x, batch_size, device, warmup, reps):
    for _ in range(warmup):
        predict(models, x, batch_size)
    times = []
    for _ in range(reps):
        sync(device)
        t0 = time.perf_counter()
        predict(models, x, batch_size)
        sync(device)
        times.append(time.perf_counter() - t0)
    return times


def summarize(times):
    mean = statistics.mean(times)
    return {
        "mean_s": mean,
        "std_s": statistics.stdev(times),
        "per_image_ms": mean / N_TEST * 1000,
    }


def load_models(names, checkpoint_dir, device):
    models = []
    for name in names:
        m = CNN()
        if checkpoint_dir:
            m.load_state_dict(torch.load(Path(checkpoint_dir) / f"{name}.pt", map_location=device))
        models.append(m.to(device).eval())
    return models


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--checkpoint-dir", default=None, help="folder with A1.pt..B3.pt (state_dicts); omit for untrained")
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()

    device = torch.device(args.device)
    torch.manual_seed(0)
    x = torch.randn(N_TEST, 1, 28, 28, device=device)  # pixel values don't affect CNN compute time
    # Without checkpoints A and B are identical architectures, so one run is enough.
    groups = ENSEMBLES if args.checkpoint_dir else {"untrained": ["A1", "A2", "A3"]}

    results = {}
    for group, names in groups.items():
        models = load_models(names, args.checkpoint_dir, device)
        singles = {n: summarize(time_pipeline([m], x, args.batch_size, device, args.warmup, args.reps))
                   for n, m in zip(names, models)}
        ens = summarize(time_pipeline(models, x, args.batch_size, device, args.warmup, args.reps))
        single_mean = statistics.mean(s["mean_s"] for s in singles.values())
        results[group] = {
            "single_models": singles,
            "single_avg_mean_s": single_mean,
            "single_avg_per_image_ms": single_mean / N_TEST * 1000,
            "ensemble": ens,
            "latency_multiplier": ens["mean_s"] / single_mean,
        }
        print(f"\n[{group}]  batch={args.batch_size}  device={device}")
        for n, s in singles.items():
            print(f"  {n:>9}: {s['mean_s']*1000:8.2f} ± {s['std_s']*1000:6.2f} ms  ({s['per_image_ms']:.4f} ms/img)")
        print(f"  {'ensemble':>9}: {ens['mean_s']*1000:8.2f} ± {ens['std_s']*1000:6.2f} ms  ({ens['per_image_ms']:.4f} ms/img)")
        print(f"  multiplier: {results[group]['latency_multiplier']:.2f}x")

    meta = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "cpu": platform.processor(),
        "torch": torch.__version__,
        "cpu_threads": torch.get_num_threads(),
        "batch_size": args.batch_size,
        "warmup": args.warmup,
        "reps": args.reps,
        "weights": "trained" if args.checkpoint_dir else "untrained",
    }
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"latency_{meta['weights']}_{device.type}_bs{args.batch_size}.json"
    path.write_text(json.dumps({"meta": meta, "results": results}, indent=2))
    print(f"\nSaved {path}")


if __name__ == "__main__":
    main()
