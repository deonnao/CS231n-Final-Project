"""
Generate all figures and tables for the paper from split-eval experiment results.
"""

import json
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

RESULTS_DIR = Path(__file__).parent.parent / "results"
FIGURES_DIR = Path(__file__).parent.parent / "figures"
PAPER_DIR = Path(__file__).parent.parent / "paper"
FIGURES_DIR.mkdir(exist_ok=True)

# Style
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})

COLORS = {
    "baseline": "#4C72B0",
    "finetuned": "#DD8452",
    "male": "#4C72B0",
    "female": "#C44E52",
    "White": "#8DA0CB",
    "Black": "#FC8D62",
    "Asian": "#66C2A5",
    "Hispanic": "#E78AC3",
    "Indian": "#A6D854",
}


def load_split_results():
    """Load the train/eval split results."""
    path = RESULTS_DIR / "split_eval_results.json"
    with open(path) as f:
        return json.load(f)


def load_results(tag):
    """Load individual eval results (for ViT-L/14 etc.)."""
    path = RESULTS_DIR / f"eval_{tag}.json"
    with open(path) as f:
        return json.load(f)


def save_fig(fig, name):
    """Save figure to both figures/ and paper/ directories."""
    fig.savefig(FIGURES_DIR / f"{name}.pdf")
    fig.savefig(FIGURES_DIR / f"{name}.png")
    fig.savefig(PAPER_DIR / f"{name}.png")
    plt.close(fig)
    print(f"  Saved {name}")


def fig1_subgroup_similarity_shifts(baseline):
    """Bar chart of mean similarity shift by demographic subgroup."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))

    for ax, attr_type in zip(axes, ["gender", "race"]):
        subgroups = baseline["subgroup_analysis"][attr_type]["subgroups"]
        names = list(subgroups.keys())
        vals = [subgroups[n]["mean_sim_shift"] for n in names]
        colors = [COLORS.get(n, "#999") for n in names]

        bars = ax.bar(names, vals, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_ylabel("Mean Similarity Shift")
        ax.set_title(f"Similarity Shift by {attr_type.title()}")
        ax.set_ylim(0, max(vals) * 1.3)

        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.0003,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    save_fig(fig, "fig1_subgroup_similarity_shifts")


def fig2_flip_rate_by_subgroup(baseline):
    """Bar chart of flip rate by subgroup."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))

    for ax, attr_type in zip(axes, ["gender", "race"]):
        subgroups = baseline["subgroup_analysis"][attr_type]["subgroups"]
        names = list(subgroups.keys())
        vals = [subgroups[n]["mean_flip_rate"] for n in names]
        colors = [COLORS.get(n, "#999") for n in names]

        bars = ax.bar(names, vals, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_ylabel("Mean Flip Rate (Top-5)")
        ax.set_title(f"Flip Rate by {attr_type.title()}")
        ax.set_ylim(0, 1.0)

        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    save_fig(fig, "fig2_flip_rate_by_subgroup")


def fig3_occupation_heatmap(baseline):
    """Heatmap of sensitivity by occupation and attribute type."""
    if "occupation_breakdown" not in baseline:
        print("  Skipping fig3 (no occupation_breakdown in split data)")
        return

    occ = baseline["occupation_breakdown"]
    sorted_occs = sorted(occ.items(), key=lambda x: x[1]["mean_sim_shift"], reverse=True)

    fig, ax = plt.subplots(figsize=(6, 5))

    occ_names = [o[0] for o in sorted_occs]
    metrics = ["mean_sim_shift", "mean_flip_rate", "mean_rank_displacement"]
    metric_labels = ["Sim. Shift", "Flip Rate", "Rank Disp."]

    data = np.zeros((len(occ_names), len(metrics)))
    for i, (name, vals) in enumerate(sorted_occs):
        for j, m in enumerate(metrics):
            data[i, j] = vals[m]

    data_norm = data.copy()
    for j in range(data.shape[1]):
        col = data[:, j]
        mn, mx = col.min(), col.max()
        if mx > mn:
            data_norm[:, j] = (col - mn) / (mx - mn)

    im = ax.imshow(data_norm, cmap="YlOrRd", aspect="auto")

    ax.set_xticks(range(len(metric_labels)))
    ax.set_xticklabels(metric_labels)
    ax.set_yticks(range(len(occ_names)))
    ax.set_yticklabels(occ_names, fontsize=8)
    ax.set_title("Attribute Sensitivity by Occupation")

    for i in range(len(occ_names)):
        for j in range(len(metrics)):
            val = data[i, j]
            fmt = ".4f" if j == 0 else ".2f" if j == 1 else ".0f"
            ax.text(j, i, f"{val:{fmt}}", ha="center", va="center", fontsize=6,
                    color="white" if data_norm[i, j] > 0.6 else "black")

    plt.colorbar(im, ax=ax, label="Normalized Intensity")
    plt.tight_layout()
    save_fig(fig, "fig3_occupation_heatmap")


def fig4_baseline_vs_finetuned(baseline, finetuned):
    """Side-by-side comparison of baseline vs fine-tuned model (split eval)."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))

    metrics = [
        ("overall_mean_sim_shift", "Mean Sim. Shift", ".4f"),
        ("overall_mean_flip_rate", "Mean Flip Rate", ".3f"),
        ("overall_mean_topk_displacement", "Mean Top-5 Disp.", ".1f"),
    ]

    for ax, (metric, label, fmt) in zip(axes, metrics):
        bval = baseline["aggregate"][metric]
        fval = finetuned["aggregate"][metric]
        bars = ax.bar(["Baseline", "Fine-tuned"], [bval, fval],
                      color=[COLORS["baseline"], COLORS["finetuned"]],
                      edgecolor="black", linewidth=0.5)
        ax.set_ylabel(label)
        ax.set_title(label, pad=12)

        max_val = max(bval, fval)
        ax.set_ylim(0, max_val * 1.25)

        for bar, val in zip(bars, [bval, fval]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max_val * 0.02,
                    f"{val:{fmt}}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    save_fig(fig, "fig4_baseline_vs_finetuned")


def fig5_ablation_lambda(split_data):
    """Line plot showing effect of lambda on metrics (from split eval data)."""
    lambdas = []
    aggs = []

    # Baseline = lambda 0
    if "baseline" in split_data:
        lambdas.append(0.0)
        aggs.append(split_data["baseline"]["aggregate"])

    for tag, lam in [("split_lam0.5", 0.5), ("split_lam1.0", 1.0)]:
        if tag in split_data:
            lambdas.append(lam)
            aggs.append(split_data[tag]["aggregate"])

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2))

    metrics = [
        ("overall_mean_sim_shift", "Mean Sim. Shift"),
        ("overall_mean_flip_rate", "Mean Flip Rate"),
        ("overall_mean_topk_displacement", "Mean Top-5 Disp."),
    ]

    for ax, (metric, label) in zip(axes, metrics):
        vals = [a[metric] for a in aggs]
        ax.plot(lambdas, vals, "o-", color=COLORS["finetuned"], markersize=6)
        ax.set_xlabel(r"$\lambda$")
        ax.set_ylabel(label)
        ax.set_title(label)

    plt.tight_layout()
    save_fig(fig, "fig5_ablation_lambda")


def fig6_model_comparison(vitb32, vitl14):
    """Compare ViT-B/32 vs ViT-L/14 baseline sensitivity."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))

    metrics = [
        ("overall_mean_sim_shift", "Mean Sim. Shift", ".4f"),
        ("overall_mean_flip_rate", "Mean Flip Rate", ".3f"),
        ("overall_mean_topk_displacement", "Mean Top-5 Disp.", ".1f"),
    ]

    for ax, (metric, label, fmt) in zip(axes, metrics):
        bval = vitb32["aggregate"][metric]
        lval = vitl14["aggregate"][metric]
        bars = ax.bar(["ViT-B/32", "ViT-L/14"], [bval, lval],
                      color=["#4C72B0", "#55A868"],
                      edgecolor="black", linewidth=0.5)
        ax.set_ylabel(label)
        ax.set_title(label, pad=16)

        max_val = max(bval, lval)
        ax.set_ylim(0, max_val * 1.4)

        for bar, val in zip(bars, [bval, lval]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max_val * 0.02,
                    f"{val:{fmt}}", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    save_fig(fig, "fig6_model_comparison")


def fig7_signed_shift_direction(baseline):
    """Show directional bias: do attributes increase or decrease similarity?"""
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))

    for ax, attr_type in zip(axes, ["gender", "race"]):
        subgroups = baseline["subgroup_analysis"][attr_type]["subgroups"]
        names = list(subgroups.keys())
        vals = [subgroups[n]["signed_shift"] for n in names]
        colors = [COLORS.get(n, "#999") for n in names]

        bars = ax.bar(names, vals, color=colors, edgecolor="black", linewidth=0.5)
        ax.axhline(y=0, color="black", linewidth=0.5, linestyle="--")
        ax.set_ylabel("Mean Signed Similarity Shift")
        ax.set_title(f"Directional Shift by {attr_type.title()}")

        for bar, val in zip(bars, vals):
            offset = -0.001 if val < 0 else 0.0005
            ax.text(bar.get_x() + bar.get_width()/2, val + offset,
                    f"{val:.4f}", ha="center",
                    va="top" if val < 0 else "bottom", fontsize=8)

    plt.tight_layout()
    save_fig(fig, "fig7_signed_shift")


def fig8_subgroup_gap_comparison(baseline, finetuned):
    """Compare subgroup gaps before and after fine-tuning."""
    metrics = [
        ("mean_sim_shift", "Similarity Shift Gap", ".4f"),
        ("mean_flip_rate", "Flip Rate Gap", ".3f"),
    ]
    attr_types = ["gender", "race"]

    fig, axes = plt.subplots(2, 2, figsize=(8, 5.5))

    for row, (metric, metric_label, fmt) in enumerate(metrics):
        for col, attr_type in enumerate(attr_types):
            ax = axes[row, col]
            b_gap = baseline["subgroup_analysis"][attr_type]["gaps"][metric]
            f_gap = finetuned["subgroup_analysis"][attr_type]["gaps"][metric]

            x = np.arange(2)
            bars = ax.bar(x, [b_gap, f_gap],
                          color=[COLORS["baseline"], COLORS["finetuned"]],
                          edgecolor="black", linewidth=0.5)
            ax.set_xticks(x)
            ax.set_xticklabels(["Baseline", "Fine-tuned"])
            ax.set_ylabel(metric_label)
            ax.set_title(f"{attr_type.title()} — {metric_label}")

            max_val = max(b_gap, f_gap)
            ax.set_ylim(0, max_val * 1.4)

            for bar, val in zip(bars, [b_gap, f_gap]):
                ax.text(bar.get_x() + bar.get_width()/2,
                        bar.get_height() + max_val * 0.03,
                        f"{val:{fmt}}", ha="center", va="bottom", fontsize=9)

            # Show % change
            if b_gap > 0:
                pct = 100 * (f_gap - b_gap) / b_gap
                ax.text(0.5, 0.92, f"{pct:+.1f}%", transform=ax.transAxes,
                        ha="center", fontsize=9, color="green" if pct < 0 else "red",
                        fontweight="bold")

    plt.tight_layout()
    save_fig(fig, "fig8_subgroup_gap_comparison")


def fig9_recall_comparison(split_data):
    """Bar chart comparing Recall@K across baseline and fine-tuned models."""
    fig, ax = plt.subplots(figsize=(7, 3.5))

    models = []
    labels = []
    if "baseline" in split_data and "recall" in split_data["baseline"]:
        models.append(split_data["baseline"]["recall"])
        labels.append("Baseline")
    if "split_lam0.5" in split_data and "recall" in split_data["split_lam0.5"]:
        models.append(split_data["split_lam0.5"]["recall"])
        labels.append(r"$\lambda=0.5$")
    if "split_lam1.0" in split_data and "recall" in split_data["split_lam1.0"]:
        models.append(split_data["split_lam1.0"]["recall"])
        labels.append(r"$\lambda=1.0$")

    k_vals = ["R@1", "R@5", "R@10"]
    x = np.arange(len(k_vals))
    width = 0.25
    colors_list = ["#4C72B0", "#DD8452", "#55A868"]

    for i, (recall, label) in enumerate(zip(models, labels)):
        vals = [recall[k] for k in k_vals]
        bars = ax.bar(x + i * width - width, vals, width, label=label,
                      color=colors_list[i], edgecolor="black", linewidth=0.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels(k_vals)
    ax.set_ylabel("Recall")
    ax.set_title("Retrieval Recall@K (Held-Out Eval Set)")
    ax.set_ylim(0.5, 1.02)
    ax.legend()

    plt.tight_layout()
    save_fig(fig, "fig9_recall_comparison")


def fig10_training_loss(split_data):
    """Training loss curves for fine-tuned models."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))

    configs = [
        ("split_lam0.5", r"$\lambda=0.5$", "#DD8452"),
        ("split_lam1.0", r"$\lambda=1.0$", "#55A868"),
    ]

    # Total loss
    for tag, label, color in configs:
        if tag in split_data and "history" in split_data[tag]:
            hist = split_data[tag]["history"]
            epochs = list(range(1, len(hist) + 1))
            total = [h["total"] for h in hist]
            axes[0].plot(epochs, total, "o-", color=color, label=label, markersize=5)

    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Total Loss")
    axes[0].set_title("Total Training Loss")
    axes[0].legend()

    # Component losses for best config (lam=1.0)
    best_tag = "split_lam1.0"
    if best_tag in split_data and "history" in split_data[best_tag]:
        hist = split_data[best_tag]["history"]
        epochs = list(range(1, len(hist) + 1))
        axes[1].plot(epochs, [h["clip"] for h in hist], "o-", color="#4C72B0",
                     label="CLIP Loss", markersize=5)
        axes[1].plot(epochs, [h["consistency"] for h in hist], "s-", color="#C44E52",
                     label="Consistency Loss", markersize=5)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        axes[1].set_title(r"Loss Components ($\lambda=1.0$)")
        axes[1].legend()

    plt.tight_layout()
    save_fig(fig, "fig10_training_loss")


def generate_latex_tables(split_data, vitl14=None):
    """Generate LaTeX tables from split eval data."""
    tables = {}

    baseline = split_data["baseline"]
    best_ft = split_data.get("split_lam1.0", split_data.get("split_lam0.5"))

    # Table 1: Main results
    b = baseline["aggregate"]
    f = best_ft["aggregate"]
    br = baseline.get("recall", {})
    fr = best_ft.get("recall", {})

    rows = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Attribute sensitivity and retrieval metrics on held-out eval set "
        r"(images 500--999). Lower sensitivity values indicate greater stability; "
        r"higher recall is better.}",
        r"\label{tab:main_results}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model & Sim. Shift & Flip Rate & Top-5 Disp. & R@1 & R@5 \\",
        r"\midrule",
    ]
    rows.append(f"Baseline ViT-B/32 & {b['overall_mean_sim_shift']:.4f} & "
                f"{b['overall_mean_flip_rate']:.3f} & "
                f"{b['overall_mean_topk_displacement']:.1f} & "
                f"{br.get('R@1', 0):.3f} & {br.get('R@5', 0):.3f} \\\\")
    rows.append(f"+ Consist. Reg. ($\\lambda$=1.0) & {f['overall_mean_sim_shift']:.4f} & "
                f"{f['overall_mean_flip_rate']:.3f} & "
                f"{f['overall_mean_topk_displacement']:.1f} & "
                f"{fr.get('R@1', 0):.3f} & {fr.get('R@5', 0):.3f} \\\\")
    if vitl14:
        v = vitl14["aggregate"]
        rows.append(f"Baseline ViT-L/14 & {v['overall_mean_sim_shift']:.4f} & "
                    f"{v['overall_mean_flip_rate']:.3f} & "
                    f"{v['overall_mean_topk_displacement']:.1f} & --- & --- \\\\")
    rows.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    tables["main_results"] = "\n".join(rows)

    # Table 2: Subgroup breakdown
    rows = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Per-subgroup attribute sensitivity on held-out eval set (baseline CLIP ViT-B/32). "
        r"Similarity shift and flip rate vary across demographic attributes.}",
        r"\label{tab:subgroup}",
        r"\begin{tabular}{llcccc}",
        r"\toprule",
        r"Type & Attribute & Sim. Shift & Flip Rate & Signed Shift \\",
        r"\midrule",
    ]
    for attr_type in ["gender", "race"]:
        subgroups = baseline["subgroup_analysis"][attr_type]["subgroups"]
        for i, (attr_val, metrics) in enumerate(subgroups.items()):
            type_label = attr_type.title() if i == 0 else ""
            rows.append(f"{type_label} & {attr_val} & {metrics['mean_sim_shift']:.4f} & "
                        f"{metrics['mean_flip_rate']:.3f} & {metrics['signed_shift']:.4f} \\\\")
        rows.append(r"\midrule")
    rows[-1] = r"\bottomrule"
    rows.extend([
        r"\end{tabular}",
        r"\end{table}",
    ])
    tables["subgroup"] = "\n".join(rows)

    # Table 3: Lambda ablation with recall
    rows = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Ablation over consistency regularization strength $\lambda$ "
        r"on held-out eval set. All models fine-tuned for 5 epochs.}",
        r"\label{tab:ablation}",
        r"\begin{tabular}{cccccc}",
        r"\toprule",
        r"$\lambda$ & Sim. Shift & Flip Rate & Top-5 Disp. & R@1 & R@5 \\",
        r"\midrule",
    ]
    for tag, lam in [("baseline", "0.0"), ("split_lam0.5", "0.5"), ("split_lam1.0", "1.0")]:
        if tag in split_data:
            a = split_data[tag]["aggregate"]
            r = split_data[tag].get("recall", {})
            rows.append(f"{lam} & {a['overall_mean_sim_shift']:.4f} & "
                        f"{a['overall_mean_flip_rate']:.3f} & "
                        f"{a['overall_mean_topk_displacement']:.1f} & "
                        f"{r.get('R@1', 0):.3f} & {r.get('R@5', 0):.3f} \\\\")
    rows.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    tables["ablation"] = "\n".join(rows)

    # Save tables
    for name, latex in tables.items():
        for d in [FIGURES_DIR, PAPER_DIR]:
            path = d / f"table_{name}.tex"
            with open(path, "w") as f_out:
                f_out.write(latex)
        print(f"  Saved table_{name}.tex")

    return tables


def main():
    print("Loading split eval results...")
    split_data = load_split_results()
    baseline = split_data["baseline"]

    # Best fine-tuned config
    best_tag = "split_lam1.0"
    best_ft = split_data.get(best_tag)

    print("\nGenerating figures from split eval data...")

    # Baseline-only figures
    fig1_subgroup_similarity_shifts(baseline)
    fig2_flip_rate_by_subgroup(baseline)
    fig3_occupation_heatmap(baseline)  # will skip if no occupation data
    fig7_signed_shift_direction(baseline)

    # Baseline vs fine-tuned
    if best_ft:
        fig4_baseline_vs_finetuned(baseline, best_ft)
        fig8_subgroup_gap_comparison(baseline, best_ft)

    # Ablation
    fig5_ablation_lambda(split_data)

    # Recall comparison
    fig9_recall_comparison(split_data)

    # Training loss
    fig10_training_loss(split_data)

    # Model comparison — prefer held-out ViT-L/14 from bootstrap results
    vitl14 = None
    try:
        bootstrap_path = RESULTS_DIR / "bootstrap_results.json"
        with open(bootstrap_path) as f:
            bootstrap_data = json.load(f)
        vitl14 = bootstrap_data["vitl14_held_out"]
        fig6_model_comparison(baseline, vitl14)
    except (FileNotFoundError, KeyError):
        try:
            vitl14 = load_results("baseline_vitl14")
            fig6_model_comparison(baseline, vitl14)
        except FileNotFoundError:
            print("  Skipping ViT-L/14 comparison (not found)")

    # LaTeX tables
    print("\nGenerating LaTeX tables...")
    generate_latex_tables(split_data, vitl14)

    print(f"\nAll figures saved to: {FIGURES_DIR}")
    print(f"Copies also saved to: {PAPER_DIR}")


if __name__ == "__main__":
    main()
