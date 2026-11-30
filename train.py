"""Training and evaluation pipeline for Ensemble A and Ensemble B (ROADMAP T1.4, T1.6-T1.10).

Implements the fixed recipe from SPEC.md Section 9 (D1-D5) and saves artifacts
according to the interface contract in SPEC.md Section 8.1.
"""

import argparse
import json
import platform
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torchvision

import config
from data import (
    get_test_labels,
    get_test_loader,
    get_train_loader,
    load_fashion_mnist,
    make_bootstrap_indices,
    save_bootstrap_indices,
)
from model import CNN


def set_seed(seed: int) -> None:
    """Fix all randomness affecting weight initialization and training order."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_env_info(device: torch.device) -> Dict[str, str]:
    """Collect hardware and software metadata for the Method section."""
    gpu_name = (
        torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else "CPU (no CUDA GPU)"
    )
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "device_type": device.type,
        "gpu": gpu_name,
        "cpu": platform.processor(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "cuda_version": str(torch.version.cuda),
    }


def model_outputs_exist(out_dir: Path, model_id: str, is_bootstrap: bool) -> bool:
    """Return True if all required artifacts for `model_id` already exist."""
    required = [
        out_dir / f"{model_id}.pt",
        out_dir / f"probs_{model_id}.npy",
    ]
    if is_bootstrap:
        required.append(out_dir / f"bootstrap_idx_{model_id}.npy")
    return all(p.exists() for p in required)


@torch.inference_mode()
def evaluate_model(
    model: nn.Module, test_loader: torch.utils.data.DataLoader, device: torch.device
) -> Tuple[np.ndarray, float]:
    """Run final evaluation on the test set in original order.

    Returns:
        probs: float32 numpy array of shape (10000, 10) with softmax probabilities.
        test_acc: scalar accuracy in [0, 1].
    """
    model.eval()
    probs_chunks: List[np.ndarray] = []
    correct = 0
    total = 0

    for xb, yb in test_loader:
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        logits = model(xb)
        probs = torch.softmax(logits, dim=1)
        probs_chunks.append(probs.cpu().numpy().astype(np.float32, copy=False))
        correct += (probs.argmax(dim=1) == yb).sum().item()
        total += yb.size(0)

    all_probs = np.concatenate(probs_chunks, axis=0).astype(np.float32, copy=False)
    assert all_probs.shape == (config.N_TEST, config.NUM_CLASSES), (
        f"Unexpected probs shape: {all_probs.shape}"
    )
    return all_probs, correct / total


def load_history(history_path: Path) -> dict:
    if history_path.exists():
        return json.loads(history_path.read_text(encoding="utf-8"))
    return {"env": {}, "config": {}, "models": {}}


def save_history(history_path: Path, history: dict) -> None:
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


def train_single_model(
    model_id: str,
    init_seed: int,
    bootstrap_seed: Optional[int],
    train_dataset,
    test_loader: torch.utils.data.DataLoader,
    test_labels: np.ndarray,
    out_dir: Path,
    device: torch.device,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    lr: float = config.LR,
    skip_existing: bool = True,
    num_workers: int = 0,
) -> dict:
    """Train one CNN model and save its checkpoint and test-set softmax outputs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    is_bootstrap = bootstrap_seed is not None

    if skip_existing and model_outputs_exist(out_dir, model_id, is_bootstrap):
        probs = np.load(out_dir / f"probs_{model_id}.npy")
        acc = float((probs.argmax(axis=1) == test_labels).mean())
        print(
            f"[{model_id}] Already exists in {out_dir} — skipping "
            f"(saved test_acc={acc * 100:.2f}%)."
        )
        return {
            "model_id": model_id,
            "skipped": True,
            "init_seed": init_seed,
            "bootstrap_seed": bootstrap_seed,
            "test_acc": acc,
        }

    # Bootstrap sampling uses an isolated RNG so init_seed stays clean.
    bootstrap_indices = None
    if is_bootstrap:
        bootstrap_indices = make_bootstrap_indices(len(train_dataset), bootstrap_seed)
        save_bootstrap_indices(bootstrap_indices, out_dir, model_id)

    # Seed everything right before model initialization and DataLoader creation.
    set_seed(init_seed)
    model = CNN().to(device)
    train_loader = get_train_loader(
        train_dataset,
        seed=init_seed,
        batch_size=batch_size,
        bootstrap_indices=bootstrap_indices,
        num_workers=num_workers,
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    epoch_records = []
    t_start = time.perf_counter()
    print(
        f"\n[{model_id}] Training on {device} | init_seed={init_seed} | "
        f"bootstrap_seed={bootstrap_seed} | epochs={epochs} | bs={batch_size} | lr={lr}"
    )

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            batch_n = yb.size(0)
            running_loss += loss.item() * batch_n
            correct += (logits.argmax(dim=1) == yb).sum().item()
            total += batch_n

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        epoch_records.append(
            {"epoch": epoch, "train_loss": epoch_loss, "train_acc": epoch_acc}
        )
        print(
            f"  [{model_id}] Epoch {epoch:2d}/{epochs} | "
            f"train_loss={epoch_loss:.4f} | train_acc={epoch_acc * 100:.2f}%"
        )

    elapsed_s = time.perf_counter() - t_start

    # Final evaluation on the test set (used ONLY here, never for tuning/selection).
    probs, test_acc = evaluate_model(model, test_loader, device)
    print(
        f"[{model_id}] Done in {elapsed_s:.1f}s | test_acc={test_acc * 100:.2f}%"
    )

    # Save checkpoint as CPU state_dict so it loads cleanly on any device.
    cpu_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(cpu_state_dict, out_dir / f"{model_id}.pt")
    np.save(out_dir / f"probs_{model_id}.npy", probs)

    return {
        "model_id": model_id,
        "skipped": False,
        "init_seed": init_seed,
        "bootstrap_seed": bootstrap_seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "elapsed_s": round(elapsed_s, 2),
        "history": epoch_records,
        "test_acc": float(test_acc),
    }


def train_all(
    out_dir: str | Path,
    data_dir: str | Path = "./data",
    model_ids: Optional[List[str]] = None,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    lr: float = config.LR,
    skip_existing: bool = True,
    device_str: Optional[str] = None,
    num_workers: int = 0,
) -> dict:
    """Train all selected models, save all SPEC 8.1 outputs and training history."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if device_str is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    env = get_env_info(device)
    print("=== Environment ===")
    for k, v in env.items():
        print(f"  {k}: {v}")

    train_dataset, test_dataset = load_fashion_mnist(data_dir=data_dir)
    test_loader = get_test_loader(test_dataset, num_workers=num_workers)
    test_labels = get_test_labels(test_dataset)

    labels_path = out_path / "test_labels.npy"
    if not labels_path.exists():
        np.save(labels_path, test_labels)
        print(f"Saved {labels_path} (shape={test_labels.shape}, dtype={test_labels.dtype})")
    else:
        existing_labels = np.load(labels_path)
        assert np.array_equal(existing_labels, test_labels), (
            "Existing test_labels.npy does not match official Fashion-MNIST test labels!"
        )

    history_path = out_path / "training_history.json"
    history = load_history(history_path)
    history["env"] = env
    history["config"] = {
        "dataset": config.DATASET_NAME,
        "norm_mean": config.NORM_MEAN,
        "norm_std": config.NORM_STD,
        "optimizer": config.OPTIMIZER,
        "lr": lr,
        "batch_size": batch_size,
        "epochs": epochs,
        "ensemble_a": config.ENSEMBLE_A,
        "ensemble_b": config.ENSEMBLE_B,
    }

    selected = model_ids if model_ids is not None else config.MODEL_IDS
    for model_id in selected:
        spec = config.MODELS[model_id]
        result = train_single_model(
            model_id=model_id,
            init_seed=spec["init_seed"],
            bootstrap_seed=spec["bootstrap_seed"],
            train_dataset=train_dataset,
            test_loader=test_loader,
            test_labels=test_labels,
            out_dir=out_path,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            skip_existing=skip_existing,
            num_workers=num_workers,
        )
        # Preserve previous epoch curves if model was skipped and already logged.
        if result["skipped"] and model_id in history.get("models", {}):
            history["models"][model_id]["test_acc"] = result["test_acc"]
        else:
            history.setdefault("models", {})[model_id] = result
        save_history(history_path, history)

    print(f"\nSaved training history to {history_path}")
    return history


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Fashion-MNIST CNN ensemble models (A1-A3, B1-B3)."
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="outputs",
        help="Directory to save checkpoints, softmax probabilities, labels, and logs.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./data",
        help="Directory for Fashion-MNIST download/cache.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=config.MODEL_IDS,
        default=config.MODEL_IDS,
        help="Subset of model IDs to train (default: all 6).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.EPOCHS,
        help=f"Number of training epochs (default from SPEC D5: {config.EPOCHS}).",
    )
    parser.add_argument(
        "--no-skip",
        action="store_true",
        help="Retrain models even if their output files already exist.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device override (e.g., 'cuda' or 'cpu'). Defaults to auto-detect.",
    )
    args = parser.parse_args()

    train_all(
        out_dir=args.out_dir,
        data_dir=args.data_dir,
        model_ids=args.models,
        epochs=args.epochs,
        skip_existing=not args.no_skip,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
