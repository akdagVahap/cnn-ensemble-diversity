"""Local 1-epoch smoke test and SPEC 8.1 contract verifier (ROADMAP T1.5).

Trains A1 (full dataset) and B1 (bootstrap sample) for 1 epoch on CPU/GPU,
then verifies:
  1. Model learns (test accuracy well above 10% chance).
  2. All output filenames, shapes, and dtypes match SPEC 8.1.
  3. Softmax probability rows sum to 1.0.
  4. Saved checkpoints reload into CNN() and reproduce identical outputs.
  5. Re-running with skip_existing=True skips already-completed models.
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch

import config
from data import get_test_loader, load_fashion_mnist
from model import CNN
from train import train_all


def run_smoke_test(out_dir: Path, data_dir: Path) -> None:
    models_to_test = ["A1", "B1"]

    # 0. Check CNN architecture and parameter count
    m0 = CNN()
    n_params = sum(p.numel() for p in m0.parameters())
    print(f"[Check] CNN() parameter count: {n_params:,}")
    assert n_params == 421_642, f"Unexpected parameter count: {n_params}"

    # 1. Run 1-epoch training for A1 and B1
    history = train_all(
        out_dir=out_dir,
        data_dir=data_dir,
        model_ids=models_to_test,
        epochs=1,
        skip_existing=False,
    )

    # 2. Verify test_labels.npy
    labels_path = out_dir / "test_labels.npy"
    assert labels_path.exists(), "Missing test_labels.npy"
    labels = np.load(labels_path)
    assert labels.shape == (config.N_TEST,), f"Bad test_labels shape: {labels.shape}"
    assert labels.dtype == np.int64, f"Bad test_labels dtype: {labels.dtype}"
    assert labels.min() == 0 and labels.max() == 9
    print(f"[Check] test_labels.npy OK: shape={labels.shape}, dtype={labels.dtype}")

    # Load one test batch to verify reloaded checkpoints reproduce saved probs
    _, test_ds = load_fashion_mnist(data_dir=data_dir)
    test_loader = get_test_loader(test_ds, batch_size=256)
    xb_first, _ = next(iter(test_loader))

    for mid in models_to_test:
        # 3. Verify probs_<id>.npy
        probs_path = out_dir / f"probs_{mid}.npy"
        assert probs_path.exists(), f"Missing {probs_path.name}"
        probs = np.load(probs_path)
        assert probs.shape == (config.N_TEST, config.NUM_CLASSES), (
            f"{mid}: bad shape {probs.shape}"
        )
        assert probs.dtype == np.float32, f"{mid}: bad dtype {probs.dtype}"
        assert np.all(probs >= 0.0) and np.all(probs <= 1.0), (
            f"{mid}: probabilities outside [0, 1]"
        )
        row_sums = probs.sum(axis=1)
        max_sum_err = float(np.max(np.abs(row_sums - 1.0)))
        assert np.allclose(row_sums, 1.0, atol=1e-5), (
            f"{mid}: probability row sums deviate by {max_sum_err}"
        )

        # 4. Verify model learned
        test_acc = float((probs.argmax(axis=1) == labels).mean())
        assert test_acc > 0.70, (
            f"{mid}: 1-epoch test accuracy too low ({test_acc * 100:.2f}%)"
        )

        # 5. Verify checkpoint reloads into CNN() and matches saved probs
        ckpt_path = out_dir / f"{mid}.pt"
        assert ckpt_path.exists(), f"Missing {ckpt_path.name}"
        reloaded = CNN()
        reloaded.load_state_dict(
            torch.load(ckpt_path, map_location="cpu", weights_only=True)
        )
        reloaded.eval()
        with torch.inference_mode():
            reloaded_probs = torch.softmax(reloaded(xb_first), dim=1).numpy()
        max_diff = float(np.max(np.abs(reloaded_probs - probs[: len(xb_first)])))
        assert max_diff < 1e-5, f"{mid}: reloaded probs differ by {max_diff}"

        # 6. Verify bootstrap indices for B1
        extra = ""
        if mid.startswith("B"):
            b_path = out_dir / f"bootstrap_idx_{mid}.npy"
            assert b_path.exists(), f"Missing {b_path.name}"
            idx = np.load(b_path)
            assert idx.shape == (config.N_TRAIN,), f"{mid}: bad bootstrap shape {idx.shape}"
            assert idx.dtype == np.int64, f"{mid}: bad bootstrap dtype {idx.dtype}"
            assert idx.min() >= 0 and idx.max() < config.N_TRAIN
            unique_frac = len(np.unique(idx)) / config.N_TRAIN
            assert 0.60 < unique_frac < 0.66, (
                f"{mid}: unexpected unique fraction {unique_frac:.4f} (expected ~0.632)"
            )
            extra = f", bootstrap_unique={unique_frac * 100:.2f}%"

        print(
            f"[Check] {mid} OK: test_acc={test_acc * 100:.2f}%, "
            f"probs={probs.shape} {probs.dtype}, max|sum-1|={max_sum_err:.2e}, "
            f"reload_diff={max_diff:.2e}{extra}"
        )

    # 7. Verify skip_existing=True skips both models
    resumed = train_all(
        out_dir=out_dir,
        data_dir=data_dir,
        model_ids=models_to_test,
        epochs=1,
        skip_existing=True,
    )
    for mid in models_to_test:
        assert mid in resumed["models"]
    print("[Check] skip_existing=True resume behavior OK")
    print("\nALL SMOKE TEST CHECKS PASSED!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--out-dir",
        type=str,
        default=None,
        help="Optional output directory (defaults to a temporary directory).",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data",
        help="Directory for Fashion-MNIST cache.",
    )
    args = parser.parse_args()

    if args.out_dir:
        run_smoke_test(Path(args.out_dir), Path(args.data_dir))
    else:
        with tempfile.TemporaryDirectory(prefix="fmnist_smoke_") as tmp:
            run_smoke_test(Path(tmp), Path(args.data_dir))


if __name__ == "__main__":
    main()
