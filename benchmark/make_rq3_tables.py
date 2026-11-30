"""Builds report Tables 3 and 4 (RQ3) from a latency JSON. ROADMAP T3.6, T3.7. Owner: Member 3.

Usage:
  python benchmark/make_rq3_tables.py results/latency_trained_cuda_bs256.json --gain A=1.2 --gain B=0.8
  (--gain = Member 2's accuracy gain over the best member, in percentage points; optional)
"""
import argparse
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("latency_json")
    p.add_argument("--gain", action="append", default=[], help="GROUP=pp, e.g. A=1.2")
    args = p.parse_args()

    data = json.loads(Path(args.latency_json).read_text())
    meta, res = data["meta"], data["results"]
    gains = {k: float(v) for k, v in (g.split("=") for g in args.gain)}
    groups = list(res)

    def row(label, fn):
        return f"| {label} | " + " | ".join(fn(res[g], g) for g in groups) + " |"

    header = "| | " + " | ".join(f"Ensemble {g}" for g in groups) + " |\n|---|" + "---|" * len(groups)
    lines = [
        f"Setup: {meta['device']}, PyTorch {meta['torch']}, batch size {meta['batch_size']}, "
        f"{meta['warmup']} warm-up, {meta['reps']} timed reps, {meta['weights']} weights, run {meta['date']}.",
        "",
        "**Table 3. Inference latency on the 10,000-image test set**",
        "",
        header,
        row("Single model, total (ms, mean ± std)", lambda r, g: "{:.2f} ± {:.2f}".format(
            r["single_avg_mean_s"] * 1000,
            sum(s["std_s"] for s in r["single_models"].values()) / len(r["single_models"]) * 1000)),
        row("Single model, per image (ms)", lambda r, g: f"{r['single_avg_per_image_ms']:.4f}"),
        row("Ensemble, total (ms, mean ± std)",
            lambda r, g: f"{r['ensemble']['mean_s'] * 1000:.2f} ± {r['ensemble']['std_s'] * 1000:.2f}"),
        row("Ensemble, per image (ms)", lambda r, g: f"{r['ensemble']['per_image_ms']:.4f}"),
        row("Latency multiplier", lambda r, g: f"{r['latency_multiplier']:.2f}×"),
        "",
        "**Table 4. Cost-to-benefit**",
        "",
        header,
        row("Accuracy gain over best member (pp)", lambda r, g: f"{gains[g]:.2f}" if g in gains else "[from Member 2]"),
        row("Latency multiplier", lambda r, g: f"{r['latency_multiplier']:.2f}×"),
        row("Extra latency per image (ms)",
            lambda r, g: f"{r['ensemble']['per_image_ms'] - r['single_avg_per_image_ms']:.4f}"),
    ]
    out = Path(args.latency_json).with_name(Path(args.latency_json).stem + "_tables.md")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
