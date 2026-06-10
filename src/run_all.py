"""
Master script: runs all experiments end-to-end.
1. Download data
2. Baseline evaluation
3. Fine-tune with consistency regularization (multiple lambda/delta settings)
4. Evaluate fine-tuned models
5. Generate figures and tables
"""

import os
import sys
import json
import time
from pathlib import Path

import torch
import clip
import numpy as np

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from dataset import setup_coco_val, COCORetrievalDataset
from prompt_pairs import (get_all_prompt_pairs, generate_prompt_pairs,
                          OCCUPATIONS, ACTIVITY_TEMPLATES)
from evaluate import (load_clip_model, evaluate_attribute_sensitivity,
                      aggregate_results, compute_subgroup_gaps,
                      compute_occupation_breakdown)
from finetune import finetune, convert_models_to_fp32

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = Path(__file__).parent.parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

MAX_IMAGES = 1000
K = 5


def save_results(output, tag):
    path = RESULTS_DIR / f"eval_{tag}.json"
    with open(path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Saved: {path}")
    return path


def run_evaluation(model, preprocess, dataset, device, tag, k=K):
    """Run full evaluation and save results."""
    prompt_pairs = get_all_prompt_pairs()
    results = evaluate_attribute_sensitivity(model, preprocess, dataset, device,
                                             prompt_pairs=prompt_pairs, k=k)
    aggregate = aggregate_results(results)
    subgroup = compute_subgroup_gaps(results)
    occupation = compute_occupation_breakdown(results)

    output = {
        "config": {"tag": tag, "k": k, "n_images": len(dataset),
                   "n_pairs": len(prompt_pairs), "device": str(device)},
        "aggregate": aggregate,
        "subgroup_analysis": subgroup,
        "occupation_breakdown": occupation,
        "per_pair_results": results,
    }
    save_results(output, tag)
    return output


def print_comparison(baseline, finetuned, tag):
    """Print side-by-side comparison of baseline vs finetuned."""
    b = baseline["aggregate"]
    f = finetuned["aggregate"]

    print(f"\n{'='*70}")
    print(f"COMPARISON: baseline vs {tag}")
    print(f"{'='*70}")
    print(f"{'Metric':<30s} {'Baseline':>12s} {'Finetuned':>12s} {'Change':>12s}")
    print("-" * 70)

    for metric in ["overall_mean_sim_shift", "overall_mean_flip_rate",
                   "overall_mean_rank_displacement", "overall_mean_topk_displacement"]:
        bv = b[metric]
        fv = f[metric]
        change = fv - bv
        pct = 100 * change / bv if bv != 0 else 0
        print(f"{metric:<30s} {bv:>12.4f} {fv:>12.4f} {change:>+8.4f} ({pct:>+.1f}%)")


def main():
    start_time = time.time()

    # ---- Step 1: Setup data ----
    print("\n" + "=" * 60)
    print("STEP 1: Setting up COCO val2017 data")
    print("=" * 60)
    images_dir, ann_file = setup_coco_val()

    # ---- Step 2: Baseline evaluation ----
    print("\n" + "=" * 60)
    print("STEP 2: Baseline CLIP ViT-B/32 evaluation")
    print("=" * 60)
    model, preprocess, device = load_clip_model("ViT-B/32")
    dataset = COCORetrievalDataset(images_dir, ann_file, transform=preprocess,
                                    max_images=MAX_IMAGES)

    baseline_results = run_evaluation(model, preprocess, dataset, device, "baseline")
    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # ---- Step 3: Also evaluate ViT-L/14 for model comparison ----
    print("\n" + "=" * 60)
    print("STEP 3: CLIP ViT-L/14 baseline evaluation")
    print("=" * 60)
    model_l, preprocess_l, device = load_clip_model("ViT-L/14")
    dataset_l = COCORetrievalDataset(images_dir, ann_file, transform=preprocess_l,
                                      max_images=MAX_IMAGES)
    vitl_results = run_evaluation(model_l, preprocess_l, dataset_l, device, "baseline_vitl14")
    del model_l, dataset_l
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # ---- Step 4: Fine-tune with consistency regularization ----
    print("\n" + "=" * 60)
    print("STEP 4: Fine-tuning with consistency regularization")
    print("=" * 60)

    prompt_pairs = get_all_prompt_pairs()

    # Ablation: different lambda values
    ablation_configs = [
        {"lam": 0.1, "delta": 0.05, "tag": "lam0.1"},
        {"lam": 0.5, "delta": 0.05, "tag": "lam0.5"},
        {"lam": 1.0, "delta": 0.05, "tag": "lam1.0"},
        {"lam": 0.5, "delta": 0.01, "tag": "delta0.01"},
        {"lam": 0.5, "delta": 0.10, "tag": "delta0.10"},
    ]

    finetuned_results = {}
    for config in ablation_configs:
        print(f"\n--- Fine-tuning: lambda={config['lam']}, delta={config['delta']} ---")

        # Reload fresh model each time
        model, preprocess, device = load_clip_model("ViT-B/32")
        dataset = COCORetrievalDataset(images_dir, ann_file, transform=preprocess,
                                        max_images=MAX_IMAGES)

        save_path = str(RESULTS_DIR / f"clip_{config['tag']}.pt")
        model, history = finetune(
            model, preprocess, dataset, device, prompt_pairs,
            epochs=5, batch_size=32, lr=1e-6,
            lam=config["lam"], delta=config["delta"],
            save_path=save_path,
        )

        # Save training history
        with open(RESULTS_DIR / f"history_{config['tag']}.json", "w") as f:
            json.dump({"config": config, "history": history}, f, indent=2)

        # Evaluate fine-tuned model
        model.eval()
        ft_results = run_evaluation(model, preprocess, dataset, device,
                                    f"finetuned_{config['tag']}")
        finetuned_results[config['tag']] = ft_results

        print_comparison(baseline_results, ft_results, config['tag'])

        del model
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # ---- Step 5: Generate comparison summary ----
    print("\n" + "=" * 60)
    print("STEP 5: Final summary")
    print("=" * 60)

    summary = {
        "baseline_vitb32": baseline_results["aggregate"],
        "baseline_vitl14": vitl_results["aggregate"],
    }
    for tag, res in finetuned_results.items():
        summary[f"finetuned_{tag}"] = res["aggregate"]

    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    elapsed = time.time() - start_time
    print(f"\nAll experiments completed in {elapsed/60:.1f} minutes")
    print(f"Results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
