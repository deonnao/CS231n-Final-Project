"""
Evaluate fine-tuned models and compare with baseline.
"""
import sys
import json
from pathlib import Path

import torch
import clip
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from dataset import setup_coco_val, COCORetrievalDataset
from prompt_pairs import get_all_prompt_pairs
from evaluate import (evaluate_attribute_sensitivity, aggregate_results,
                      compute_subgroup_gaps, compute_occupation_breakdown)
from finetune import convert_models_to_fp32

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = Path(__file__).parent.parent / "results"


def eval_model(model_path, tag, max_images=1000, k=5):
    """Load a fine-tuned model and evaluate it."""
    print(f"\n{'='*60}")
    print(f"Evaluating: {tag}")
    print(f"{'='*60}")

    images_dir, ann_file = setup_coco_val()
    model, preprocess = clip.load("ViT-B/32", device=DEVICE)
    convert_models_to_fp32(model)

    # Load fine-tuned weights
    state_dict = torch.load(model_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    dataset = COCORetrievalDataset(images_dir, ann_file, transform=preprocess,
                                    max_images=max_images)
    prompt_pairs = get_all_prompt_pairs()

    results = evaluate_attribute_sensitivity(model, preprocess, dataset, DEVICE,
                                             prompt_pairs=prompt_pairs, k=k)
    aggregate = aggregate_results(results)
    subgroup = compute_subgroup_gaps(results)
    occupation = compute_occupation_breakdown(results)

    output = {
        "config": {"tag": tag, "k": k, "n_images": len(dataset),
                   "model_path": str(model_path)},
        "aggregate": aggregate,
        "subgroup_analysis": subgroup,
        "occupation_breakdown": occupation,
        "per_pair_results": results,
    }

    out_path = RESULTS_DIR / f"eval_{tag}.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Mean sim shift:  {aggregate['overall_mean_sim_shift']:.4f}")
    print(f"Mean flip rate:  {aggregate['overall_mean_flip_rate']:.3f}")
    print(f"Mean rank disp:  {aggregate['overall_mean_rank_displacement']:.1f}")
    print(f"Mean top-5 disp: {aggregate['overall_mean_topk_displacement']:.1f}")
    print(f"Saved: {out_path}")

    return output


def compare(baseline_path, ft_results):
    """Print comparison table."""
    with open(baseline_path) as f:
        baseline = json.load(f)

    b = baseline["aggregate"]
    print(f"\n{'='*80}")
    print(f"{'Metric':<35s} {'Baseline':>10s} {'Finetuned':>10s} {'Change':>10s} {'%':>8s}")
    print("-" * 80)
    for metric in ["overall_mean_sim_shift", "overall_mean_flip_rate",
                   "overall_mean_rank_displacement", "overall_mean_topk_displacement"]:
        bv = b[metric]
        fv = ft_results["aggregate"][metric]
        change = fv - bv
        pct = 100 * change / bv if bv != 0 else 0
        print(f"{metric:<35s} {bv:>10.4f} {fv:>10.4f} {change:>+10.4f} {pct:>+7.1f}%")


if __name__ == "__main__":
    # Find all fine-tuned model checkpoints
    model_files = sorted(RESULTS_DIR.glob("clip_lam*.pt"))
    print(f"Found {len(model_files)} fine-tuned models")

    baseline_path = RESULTS_DIR / "eval_baseline.json"

    for mf in model_files:
        tag = "finetuned_" + mf.stem.replace("clip_", "")
        ft_results = eval_model(mf, tag)
        compare(baseline_path, ft_results)
