"""RQ1 (Accuracy) and RQ2 (Disagreement & Error Diversity) analysis for Fashion-MNIST ensembles.

SPEC Sections 5, 6.1, 6.2, 8.1 | ROADMAP T2.1-T2.8 | Owner: Member 2.
Uses only NumPy and Matplotlib (no PyTorch, no retraining).

Usage:
  py analysis/analyze_ensembles.py
  py analysis/analyze_ensembles.py --outputs-dir training-results --results-dir results
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Import shared project configuration (SPEC 8, ROADMAP M5)
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from config import ENSEMBLE_A, ENSEMBLE_B, N_TEST, NUM_CLASSES

FASHION_MNIST_CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

ENSEMBLES = {
    "A": {
        "label": "Ensemble A (Seed diversity)",
        "short_label": "Ensemble A\n(Seeds)",
        "members": list(ENSEMBLE_A.keys()),
    },
    "B": {
        "label": "Ensemble B (Bootstrap diversity)",
        "short_label": "Ensemble B\n(Bootstrap)",
        "members": list(ENSEMBLE_B.keys()),
    },
}


def resolve_outputs_dir(cli_dir: str | None) -> Path:
    """Resolve input directory: explicit CLI path, else outputs/, else training-results/."""
    if cli_dir is not None:
        path = Path(cli_dir)
        if not path.is_dir():
            raise FileNotFoundError(f"Outputs directory not found: {path}")
        return path

    for candidate in (REPO_ROOT / "outputs", REPO_ROOT / "training-results"):
        if (candidate / "test_labels.npy").is_file():
            return candidate

    raise FileNotFoundError(
        "Could not locate test_labels.npy in 'outputs/' or 'training-results/'. "
        "Pass --outputs-dir explicitly."
    )


def load_and_validate_inputs(
    outputs_dir: Path,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    """Load test labels and softmax probabilities, validating shapes, dtypes, and row sums."""
    labels_path = outputs_dir / "test_labels.npy"
    labels = np.load(labels_path)

    if labels.shape != (N_TEST,):
        raise ValueError(f"test_labels.npy shape {labels.shape} != expected ({N_TEST},)")
    if labels.dtype != np.int64:
        raise ValueError(f"test_labels.npy dtype {labels.dtype} != expected int64")
    if labels.min() < 0 or labels.max() >= NUM_CLASSES:
        raise ValueError(
            f"test_labels.npy values out of range [0, {NUM_CLASSES - 1}]: "
            f"[{labels.min()}, {labels.max()}]"
        )

    probs: dict[str, np.ndarray] = {}
    validation_summary: dict[str, dict] = {
        "test_labels": {
            "shape": list(labels.shape),
            "dtype": str(labels.dtype),
            "num_classes_present": int(len(np.unique(labels))),
        }
    }

    for group in ("A", "B"):
        for model_id in ENSEMBLES[group]["members"]:
            prob_path = outputs_dir / f"probs_{model_id}.npy"
            arr = np.load(prob_path)

            if arr.shape != (N_TEST, NUM_CLASSES):
                raise ValueError(
                    f"probs_{model_id}.npy shape {arr.shape} != expected ({N_TEST}, {NUM_CLASSES})"
                )
            if arr.dtype != np.float32:
                raise ValueError(
                    f"probs_{model_id}.npy dtype {arr.dtype} != expected float32"
                )
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"probs_{model_id}.npy contains NaN or Inf values")
            if arr.min() < -1e-6 or arr.max() > 1.0 + 1e-6:
                raise ValueError(
                    f"probs_{model_id}.npy probabilities out of [0, 1]: "
                    f"[{float(arr.min())}, {float(arr.max())}]"
                )

            row_sums = arr.sum(axis=1)
            max_row_sum_dev = float(np.max(np.abs(row_sums - 1.0)))
            if max_row_sum_dev > 1e-5:
                raise ValueError(
                    f"probs_{model_id}.npy rows do not sum to 1 (max deviation {max_row_sum_dev:.3e})"
                )

            probs[model_id] = arr
            validation_summary[model_id] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "max_row_sum_dev": max_row_sum_dev,
            }

    return labels, probs, validation_summary


def analyze_ensemble(
    member_ids: list[str],
    probs: dict[str, np.ndarray],
    labels: np.ndarray,
) -> tuple[dict, np.ndarray]:
    """Compute all SPEC 5, 6.1, and 6.2 metrics for a 3-model probability-averaged ensemble."""
    n = len(labels)
    member_probs = [probs[mid] for mid in member_ids]

    # T2.1: Unweighted softmax probability averaging followed by argmax (SPEC 5)
    ensemble_probs = np.mean([p.astype(np.float64) for p in member_probs], axis=0)
    ensemble_preds = np.argmax(ensemble_probs, axis=1)

    member_preds = {mid: np.argmax(probs[mid], axis=1) for mid in member_ids}
    member_correct = {mid: (member_preds[mid] == labels) for mid in member_ids}

    # T2.2: Accuracy metrics (SPEC 6.1)
    member_acc_pct = {
        mid: float(np.mean(member_correct[mid]) * 100.0) for mid in member_ids
    }
    acc_values = list(member_acc_pct.values())
    member_mean_pct = float(np.mean(acc_values))
    member_std_pct = float(np.std(acc_values, ddof=1))  # sample std (ddof=1)
    best_member_id = max(member_ids, key=lambda m: member_acc_pct[m])
    best_member_acc_pct = member_acc_pct[best_member_id]

    ensemble_correct = ensemble_preds == labels
    ensemble_acc_pct = float(np.mean(ensemble_correct) * 100.0)
    gain_over_best_pp = float(ensemble_acc_pct - best_member_acc_pct)
    gain_over_mean_pp = float(ensemble_acc_pct - member_mean_pct)

    # T2.3: Disagreement metrics (SPEC 6.2)
    pairwise_disagreement_pct: dict[str, float] = {}
    for m1, m2 in combinations(member_ids, 2):
        rate = float(np.mean(member_preds[m1] != member_preds[m2]) * 100.0)
        pairwise_disagreement_pct[f"{m1}-{m2}"] = rate
    mean_pairwise_disagreement_pct = float(np.mean(list(pairwise_disagreement_pct.values())))

    p0, p1, p2 = (member_preds[m] for m in member_ids)
    all_3_agree_mask = (p0 == p1) & (p1 == p2)
    all_3_differ_mask = (p0 != p1) & (p0 != p2) & (p1 != p2)
    exactly_2_agree_mask = (~all_3_agree_mask) & (~all_3_differ_mask)

    all_3_agree_count = int(np.sum(all_3_agree_mask))
    exactly_2_agree_count = int(np.sum(exactly_2_agree_mask))
    all_3_differ_count = int(np.sum(all_3_differ_mask))
    assert all_3_agree_count + exactly_2_agree_count + all_3_differ_count == n

    # T2.4: Error overlap, corrected/broken cases, and net effect (SPEC 6.2)
    num_members_correct = sum(member_correct[m].astype(np.int32) for m in member_ids)
    all_3_wrong_mask = num_members_correct == 0
    at_least_one_right_mask = num_members_correct >= 1
    all_3_right_mask = num_members_correct == 3

    corrected_mask = ensemble_correct & (num_members_correct < 3)
    broken_mask = (~ensemble_correct) & (num_members_correct >= 1)

    all_3_wrong_count = int(np.sum(all_3_wrong_mask))
    at_least_one_right_count = int(np.sum(at_least_one_right_mask))
    all_3_right_count = int(np.sum(all_3_right_mask))
    corrected_count = int(np.sum(corrected_mask))
    broken_count = int(np.sum(broken_mask))
    net_effect_count = corrected_count - broken_count
    all_3_wrong_but_ens_right_count = int(np.sum(ensemble_correct & all_3_wrong_mask))

    metrics = {
        "members": member_ids,
        "member_accuracy_pct": {k: round(v, 4) for k, v in member_acc_pct.items()},
        "member_mean_pct": round(member_mean_pct, 4),
        "member_std_pct": round(member_std_pct, 4),
        "best_member": best_member_id,
        "best_member_accuracy_pct": round(best_member_acc_pct, 4),
        "ensemble_accuracy_pct": round(ensemble_acc_pct, 4),
        "gain_over_best_pp": round(gain_over_best_pp, 4),
        "gain_over_mean_pp": round(gain_over_mean_pp, 4),
        "pairwise_disagreement_pct": {
            k: round(v, 4) for k, v in pairwise_disagreement_pct.items()
        },
        "mean_pairwise_disagreement_pct": round(mean_pairwise_disagreement_pct, 4),
        "agreement_breakdown": {
            "all_3_agree_pct": round(all_3_agree_count / n * 100.0, 4),
            "exactly_2_agree_pct": round(exactly_2_agree_count / n * 100.0, 4),
            "all_3_differ_pct": round(all_3_differ_count / n * 100.0, 4),
            "all_3_agree_count": all_3_agree_count,
            "exactly_2_agree_count": exactly_2_agree_count,
            "all_3_differ_count": all_3_differ_count,
        },
        "error_overlap": {
            "all_3_wrong_pct": round(all_3_wrong_count / n * 100.0, 4),
            "at_least_one_right_pct": round(at_least_one_right_count / n * 100.0, 4),
            "all_3_right_pct": round(all_3_right_count / n * 100.0, 4),
            "all_3_wrong_count": all_3_wrong_count,
            "at_least_one_right_count": at_least_one_right_count,
            "all_3_right_count": all_3_right_count,
            "all_3_wrong_rescued_by_prob_avg_count": all_3_wrong_but_ens_right_count,
        },
        "correction_effect": {
            "corrected_pct": round(corrected_count / n * 100.0, 4),
            "broken_pct": round(broken_count / n * 100.0, 4),
            "net_effect_pct": round(net_effect_count / n * 100.0, 4),
            "corrected_count": corrected_count,
            "broken_count": broken_count,
            "net_effect_count": net_effect_count,
        },
    }
    return metrics, ensemble_preds


def build_tables_markdown(results: dict[str, dict]) -> str:
    """Format RQ1 Table 1 and RQ2 Table 2 (plus pairwise breakdown) in Markdown."""
    a, b = results["A"], results["B"]
    a_ids, b_ids = a["members"], b["members"]

    def fmt_gain(v: float) -> str:
        return f"+{v:.2f}" if v >= 0 else f"{v:.2f}"

    a_ag = a["agreement_breakdown"]
    b_ag = b["agreement_breakdown"]
    a_eo = a["error_overlap"]
    b_eo = b["error_overlap"]
    a_ce = a["correction_effect"]
    b_ce = b["correction_effect"]

    lines = [
        "**Table 1. Test accuracy (%)**",
        "",
        "| Model | Ensemble A (seeds) | Ensemble B (bootstrap) |",
        "|---|---|---|",
        f"| Model 1 (A1 / B1) | {a['member_accuracy_pct'][a_ids[0]]:.2f} | {b['member_accuracy_pct'][b_ids[0]]:.2f} |",
        f"| Model 2 (A2 / B2) | {a['member_accuracy_pct'][a_ids[1]]:.2f} | {b['member_accuracy_pct'][b_ids[1]]:.2f} |",
        f"| Model 3 (A3 / B3) | {a['member_accuracy_pct'][a_ids[2]]:.2f} | {b['member_accuracy_pct'][b_ids[2]]:.2f} |",
        f"| Model mean ± std | {a['member_mean_pct']:.2f} ± {a['member_std_pct']:.2f} | {b['member_mean_pct']:.2f} ± {b['member_std_pct']:.2f} |",
        f"| **Ensemble** | **{a['ensemble_accuracy_pct']:.2f}** | **{b['ensemble_accuracy_pct']:.2f}** |",
        f"| Gain over best member (pp) | {fmt_gain(a['gain_over_best_pp'])} | {fmt_gain(b['gain_over_best_pp'])} |",
        f"| Gain over mean member (pp) | {fmt_gain(a['gain_over_mean_pp'])} | {fmt_gain(b['gain_over_mean_pp'])} |",
        "",
        "**Table 2. Diversity metrics (% of test set)**",
        "",
        "| Metric | Ensemble A | Ensemble B |",
        "|---|---|---|",
        f"| Pairwise disagreement (M1–M2 / M1–M3 / M2–M3) | "
        f"{a['pairwise_disagreement_pct']['A1-A2']:.2f} / {a['pairwise_disagreement_pct']['A1-A3']:.2f} / {a['pairwise_disagreement_pct']['A2-A3']:.2f} | "
        f"{b['pairwise_disagreement_pct']['B1-B2']:.2f} / {b['pairwise_disagreement_pct']['B1-B3']:.2f} / {b['pairwise_disagreement_pct']['B2-B3']:.2f} |",
        f"| Mean pairwise disagreement | {a['mean_pairwise_disagreement_pct']:.2f} | {b['mean_pairwise_disagreement_pct']:.2f} |",
        f"| All 3 agree / exactly 2 agree / all differ | "
        f"{a_ag['all_3_agree_pct']:.2f} / {a_ag['exactly_2_agree_pct']:.2f} / {a_ag['all_3_differ_pct']:.2f} | "
        f"{b_ag['all_3_agree_pct']:.2f} / {b_ag['exactly_2_agree_pct']:.2f} / {b_ag['all_3_differ_pct']:.2f} |",
        f"| All 3 wrong | {a_eo['all_3_wrong_pct']:.2f} | {b_eo['all_3_wrong_pct']:.2f} |",
        f"| At least one right | {a_eo['at_least_one_right_pct']:.2f} | {b_eo['at_least_one_right_pct']:.2f} |",
        f"| Corrected by ensemble | {a_ce['corrected_pct']:.2f} ({a_ce['corrected_count']}) | {b_ce['corrected_pct']:.2f} ({b_ce['corrected_count']}) |",
        f"| Broken by ensemble | {a_ce['broken_pct']:.2f} ({a_ce['broken_count']}) | {b_ce['broken_pct']:.2f} ({b_ce['broken_count']}) |",
        f"| Net effect (corrected − broken) | {fmt_gain(a_ce['net_effect_pct'])} ({a_ce['net_effect_count']:+d}) | {fmt_gain(b_ce['net_effect_pct'])} ({b_ce['net_effect_count']:+d}) |",
    ]
    return "\n".join(lines) + "\n"


def plot_disagreement_vs_gain(results: dict[str, dict], out_path: Path) -> None:
    """T2.7 Figure 1: Mean pairwise disagreement vs. accuracy gains for Ensemble A and B."""
    a, b = results["A"], results["B"]
    groups = ["Ensemble A\n(Seeds)", "Ensemble B\n(Bootstrap)"]
    x = np.arange(len(groups))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 4.3), dpi=180)
    fig.suptitle(
        "Mean Pairwise Disagreement vs. Ensemble Accuracy Gain",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Left panel: Mean pairwise disagreement (with individual pair dots)
    dis_means = [a["mean_pairwise_disagreement_pct"], b["mean_pairwise_disagreement_pct"]]
    colors_ab = ["#2B6CB0", "#DD6B20"]
    bars1 = ax1.bar(x, dis_means, width=0.52, color=colors_ab, edgecolor="#222222", linewidth=0.8)

    max_pair_vals = []
    for idx, res in enumerate((a, b)):
        pair_vals = list(res["pairwise_disagreement_pct"].values())
        max_pair_vals.append(max(pair_vals))
        jitter = np.linspace(-0.11, 0.11, len(pair_vals))
        ax1.scatter(
            np.full(len(pair_vals), x[idx]) + jitter,
            pair_vals,
            color="#1A202C",
            s=30,
            zorder=5,
            label="Individual pairs" if idx == 0 else None,
        )

    for bar, val, top_dot in zip(bars1, dis_means, max_pair_vals):
        y_text = max(val, top_dot) + 0.35
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            y_text,
            f"mean: {val:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    ax1.set_title("Mean Pairwise Disagreement", fontsize=11, pad=8)
    ax1.set_ylabel("Disagreement Rate (% of Test Set)", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=10)
    ax1.set_ylim(0, max(max_pair_vals) + 1.6)
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="lower right", frameon=True, fontsize=8.5)

    # Right panel: Accuracy gain over best member and over mean member
    gain_best = [a["gain_over_best_pp"], b["gain_over_best_pp"]]
    gain_mean = [a["gain_over_mean_pp"], b["gain_over_mean_pp"]]
    w = 0.32
    bars_best = ax2.bar(
        x - w / 2, gain_best, width=w, color="#2F855A", edgecolor="#222222", linewidth=0.8,
        label="Gain over best member",
    )
    bars_mean = ax2.bar(
        x + w / 2, gain_mean, width=w, color="#68D391", edgecolor="#222222", linewidth=0.8,
        label="Gain over mean member",
    )

    for bars in (bars_best, bars_mean):
        for bar in bars:
            val = bar.get_height()
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.04,
                f"+{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9.5,
                fontweight="bold",
            )

    ax2.set_title("Ensemble Accuracy Gain", fontsize=11, pad=8)
    ax2.set_ylabel("Accuracy Gain (percentage points)", fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(groups, fontsize=10)
    ax2.set_ylim(0, max(gain_mean) + 0.45)
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_corrected_vs_broken(results: dict[str, dict], out_path: Path) -> None:
    """T2.7 Figure 2: Corrected vs. broken test example counts and net effect for A and B."""
    a_ce = results["A"]["correction_effect"]
    b_ce = results["B"]["correction_effect"]

    groups = ["Ensemble A (Seeds)", "Ensemble B (Bootstrap)"]
    x = np.arange(len(groups))
    w = 0.25

    corrected = [a_ce["corrected_count"], b_ce["corrected_count"]]
    broken = [a_ce["broken_count"], b_ce["broken_count"]]
    net = [a_ce["net_effect_count"], b_ce["net_effect_count"]]

    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=180)
    b1 = ax.bar(
        x - w, corrected, width=w, color="#2F855A", edgecolor="#222222", linewidth=0.8,
        label="Corrected (ensemble right, ≥1 member wrong)",
    )
    b2 = ax.bar(
        x, broken, width=w, color="#C53030", edgecolor="#222222", linewidth=0.8,
        label="Broken (ensemble wrong, ≥1 member right)",
    )
    b3 = ax.bar(
        x + w, net, width=w, color="#2B6CB0", edgecolor="#222222", linewidth=0.8,
        label="Net effect (corrected − broken)",
    )

    for bars, is_net in ((b1, False), (b2, False), (b3, True)):
        for bar in bars:
            val = int(round(bar.get_height()))
            pct = val / N_TEST * 100.0
            prefix = "+" if is_net and val >= 0 else ""
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 14,
                f"{prefix}{val}\n({prefix}{pct:.2f}%)",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_title(
        "Corrected vs. Broken Test Examples (out of 10,000)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_ylabel("Number of Test Images", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=10.5)
    ax.set_ylim(0, max(corrected) + 270)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper center", frameon=True, fontsize=8.5, ncol=1)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Compute a 10x10 confusion matrix using NumPy only (rows=true, cols=predicted)."""
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def plot_confusion_matrices(
    y_true: np.ndarray,
    member_pred: np.ndarray,
    member_name: str,
    member_acc: float,
    ens_pred: np.ndarray,
    ens_name: str,
    ens_acc: float,
    out_path: Path,
) -> dict:
    """T2.8 (Optional): Side-by-side confusion matrices for one member and its ensemble."""
    cm_member = compute_confusion_matrix(y_true, member_pred)
    cm_ens = compute_confusion_matrix(y_true, ens_pred)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8), dpi=180)
    fig.suptitle(
        f"Confusion Matrices on Fashion-MNIST Test Set: {member_name} vs. {ens_name}",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    vmax = max(int(cm_member.max()), int(cm_ens.max()))
    panels = [
        (axes[0], cm_member, f"{member_name} (Test Acc: {member_acc:.2f}%)"),
        (axes[1], cm_ens, f"{ens_name} (Test Acc: {ens_acc:.2f}%)"),
    ]

    for ax, cm, title in panels:
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=vmax)
        ax.set_title(title, fontsize=11, pad=8)
        ax.set_xlabel("Predicted Class", fontsize=10)
        ax.set_ylabel("True Class", fontsize=10)
        ticks = np.arange(NUM_CLASSES)
        ax.set_xticks(ticks)
        ax.set_yticks(ticks)
        ax.set_xticklabels(FASHION_MNIST_CLASSES, rotation=42, ha="right", fontsize=8.5)
        ax.set_yticklabels(FASHION_MNIST_CLASSES, fontsize=8.5)

        thresh = vmax * 0.52
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                val = int(cm[i, j])
                ax.text(
                    j,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if val > thresh else "#1A202C",
                    fontweight="bold" if i == j else "normal",
                )

    fig.subplots_adjust(left=0.09, right=0.89, top=0.87, bottom=0.20, wspace=0.34)
    cax = fig.add_axes([0.915, 0.20, 0.018, 0.67])
    fig.colorbar(im, cax=cax, label="Image count")
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    per_class = {}
    for c, cname in enumerate(FASHION_MNIST_CLASSES):
        total = int(cm_member[c].sum())
        m_acc = float(cm_member[c, c] / total * 100.0)
        e_acc = float(cm_ens[c, c] / total * 100.0)
        per_class[cname] = {
            "member_acc_pct": round(m_acc, 4),
            "ensemble_acc_pct": round(e_acc, 4),
            "delta_pp": round(e_acc - m_acc, 4),
        }
    return per_class


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute RQ1 & RQ2 accuracy and diversity metrics, tables, and plots."
    )
    parser.add_argument(
        "--outputs-dir",
        default=None,
        help="Directory containing probs_A1..B3.npy and test_labels.npy (default: outputs/ or training-results/).",
    )
    parser.add_argument(
        "--results-dir",
        default=str(REPO_ROOT / "results"),
        help="Directory to write JSON, Markdown tables, and PNG figures (default: results/).",
    )
    parser.add_argument(
        "--skip-confusion-matrix",
        action="store_true",
        help="Skip optional T2.8 confusion matrix figure.",
    )
    args = parser.parse_args()

    outputs_dir = resolve_outputs_dir(args.outputs_dir)
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    labels, probs, validation = load_and_validate_inputs(outputs_dir)
    print(f"Validated inputs from: {outputs_dir}")

    results: dict[str, dict] = {}
    ens_preds: dict[str, np.ndarray] = {}
    for group in ("A", "B"):
        metrics, preds = analyze_ensemble(ENSEMBLES[group]["members"], probs, labels)
        results[group] = metrics
        ens_preds[group] = preds

    # Optional T2.8: Confusion matrix for best individual model (A1) vs Ensemble A
    per_class_summary = None
    if not args.skip_confusion_matrix:
        best_a = results["A"]["best_member"]
        per_class_summary = plot_confusion_matrices(
            y_true=labels,
            member_pred=np.argmax(probs[best_a], axis=1),
            member_name=best_a,
            member_acc=results["A"]["member_accuracy_pct"][best_a],
            ens_pred=ens_preds["A"],
            ens_name="Ensemble A",
            ens_acc=results["A"]["ensemble_accuracy_pct"],
            out_path=results_dir / "rq2_confusion_matrices.png",
        )

    payload = {
        "meta": {
            "date": datetime.now().isoformat(timespec="seconds"),
            "outputs_dir": str(outputs_dir.relative_to(REPO_ROOT))
            if outputs_dir.is_relative_to(REPO_ROOT)
            else str(outputs_dir),
            "n_test": N_TEST,
            "num_classes": NUM_CLASSES,
            "std_ddof": 1,
            "combination": "unweighted_softmax_probability_averaging",
            "validation": validation,
        },
        "results": results,
    }
    if per_class_summary is not None:
        payload["confusion_matrix_comparison"] = {
            "member": results["A"]["best_member"],
            "ensemble": "A",
            "per_class_accuracy_pct": per_class_summary,
        }

    json_path = results_dir / "rq1_rq2_metrics.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    tables_md = build_tables_markdown(results)
    tables_path = results_dir / "rq1_rq2_tables.md"
    tables_path.write_text(tables_md, encoding="utf-8")

    # T2.7 Figures
    plot_disagreement_vs_gain(results, results_dir / "rq2_disagreement_vs_gain.png")
    plot_corrected_vs_broken(results, results_dir / "rq2_corrected_vs_broken.png")

    print("\n" + tables_md)
    print(f"Saved: {json_path}")
    print(f"Saved: {tables_path}")
    print(f"Saved: {results_dir / 'rq2_disagreement_vs_gain.png'}")
    print(f"Saved: {results_dir / 'rq2_corrected_vs_broken.png'}")
    if not args.skip_confusion_matrix:
        print(f"Saved: {results_dir / 'rq2_confusion_matrices.png'}")


if __name__ == "__main__":
    main()
