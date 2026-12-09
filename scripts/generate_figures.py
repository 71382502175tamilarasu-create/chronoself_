"""Generate publication-ready Matplotlib charts directly from saved experiment results."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "chronoself_mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description="Render ChronoSelf academic figures from results.json.")
    parser.add_argument("--input", type=Path, default=Path("artifacts/experiments/results.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("artifacts/figures"))
    args = parser.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Model & Baseline Comparison
    comp = data.get("model_comparison", [])
    if comp:
        names = [r["model_name"].replace("baseline_", "base_") for r in comp]
        accs = [r["accuracy"] for r in comp]
        f1s = [r["macro_f1"] for r in comp]
        x = range(len(names))
        fig, ax = plt.subplots(figsize=(10, 4.5))
        ax.bar([i - 0.18 for i in x], accs, width=0.35, label="Accuracy", color="#6366f1")
        ax.bar([i + 0.18 for i in x], f1s, width=0.35, label="Macro F1", color="#22d3ee")
        ax.set_xticks(list(x))
        ax.set_xticklabels(names, rotation=20, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.set_title(f"ChronoSelf Model Comparison ({data.get('data_source', '')})")
        ax.legend()
        fig.tight_layout()
        fig.savefig(args.out_dir / "model_comparison.png", dpi=160)
        plt.close(fig)

    # 2. Three-Clock Ablation Study
    abl = data.get("three_clock_ablation", [])
    if abl:
        names = [r["model_name"].replace("ablation_", "") for r in abl]
        accs = [r["accuracy"] for r in abl]
        fig, ax = plt.subplots(figsize=(9, 4.2))
        ax.bar(names, accs, color="#14b8a6")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Accuracy")
        ax.set_title("Three-Clock Ablation Study")
        plt.xticks(rotation=20, ha="right")
        fig.tight_layout()
        fig.savefig(args.out_dir / "three_clock_ablation.png", dpi=160)
        plt.close(fig)

    # 3. Selective Risk-Coverage Curve (Predictability Score Abstention)
    rc = data.get("selective_risk_coverage", [])
    if rc:
        cov = [r["coverage"] for r in rc]
        s_acc = [r["selective_accuracy"] for r in rc]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(cov, s_acc, marker="o", color="#f59e0b", linewidth=2)
        ax.set_xlim(0, 1.05)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Coverage (1 - Abstention Rate)")
        ax.set_ylabel("Selective Accuracy")
        ax.set_title("Predictability Abstention: Risk-Coverage Curve")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.out_dir / "selective_risk_coverage.png", dpi=160)
        plt.close(fig)

    # 4. Few-Shot Personalization Curve
    fs = data.get("few_shot_curve", [])
    if fs:
        days = [pt["adaptation_days"] for pt in fs]
        gen = [pt["general_accuracy"] for pt in fs]
        pers = [pt["personalized_accuracy"] for pt in fs]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(days, gen, linestyle="--", marker="s", label="General Zero-Shot", color="#94a3b8")
        ax.plot(days, pers, marker="o", label="Few-Shot Personalized", color="#22c55e", linewidth=2)
        ax.set_xticks(days)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Personal History Horizon (Days)")
        ax.set_ylabel("Test Accuracy")
        ax.set_title("Few-Shot Personalization Curve (1, 3, 7, 14 Days)")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(args.out_dir / "few_shot_curve.png", dpi=160)
        plt.close(fig)

    print(f"Generated figures in {args.out_dir}")


if __name__ == "__main__":
    main()
