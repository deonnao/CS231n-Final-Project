"""
Proper train/eval split fine-tuning:
- Train on images 0-499 (first 500)
- Evaluate on images 500-999 (next 500)
"""
import sys
import json
from pathlib import Path

import torch
import clip
import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from dataset import setup_coco_val, COCORetrievalDataset
from prompt_pairs import get_all_prompt_pairs
from evaluate import (evaluate_attribute_sensitivity, aggregate_results,
                      compute_subgroup_gaps, compute_occupation_breakdown,
                      encode_images, encode_text)
from finetune import finetune, convert_models_to_fp32
from recall_at_k import compute_recall_at_k

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = Path(__file__).parent.parent / "results"


def main():
    images_dir, ann_file = setup_coco_val()
    prompt_pairs = get_all_prompt_pairs()

    # ---- Baseline on held-out eval set (500-999) ----
    print("=" * 60)
    print("BASELINE on held-out eval set (images 500-999)")
    print("=" * 60)
    model, preprocess = clip.load("ViT-B/32", device=DEVICE)
    model.eval()

    # Load full 1000, then split
    full_dataset = COCORetrievalDataset(images_dir, ann_file, transform=preprocess, max_images=1000)

    # Create eval-only wrapper (images 500-999)
    class SubsetDataset:
        def __init__(self, dataset, start, end):
            self.dataset = dataset
            self.start = start
            self.end = end
        def __len__(self):
            return self.end - self.start
        def __getitem__(self, idx):
            return self.dataset[self.start + idx]

    eval_dataset = SubsetDataset(full_dataset, 500, 1000)
    train_dataset = SubsetDataset(full_dataset, 0, 500)

    # Baseline eval
    baseline_results = evaluate_attribute_sensitivity(
        model, preprocess, eval_dataset, DEVICE, prompt_pairs=prompt_pairs, k=5)
    baseline_agg = aggregate_results(baseline_results)
    baseline_subgroup = compute_subgroup_gaps(baseline_results)

    # Baseline Recall@K on eval set
    image_features = encode_images(model, preprocess, eval_dataset, DEVICE)
    captions = [eval_dataset[i][1][0] for i in range(len(eval_dataset))]
    text_features = encode_text(model, captions, DEVICE)
    baseline_recall = compute_recall_at_k(image_features, text_features)

    print(f"Baseline (eval set): sim={baseline_agg['overall_mean_sim_shift']:.4f}, "
          f"flip={baseline_agg['overall_mean_flip_rate']:.3f}, "
          f"R@1={baseline_recall['R@1']:.3f}, R@5={baseline_recall['R@5']:.3f}")

    del model
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # ---- Fine-tune on train set (0-499), eval on held-out (500-999) ----
    configs = [
        {"lam": 0.5, "delta": 0.0, "tag": "split_lam0.5"},
        {"lam": 1.0, "delta": 0.0, "tag": "split_lam1.0"},
    ]

    all_results = {
        "baseline": {
            "aggregate": baseline_agg,
            "subgroup_analysis": baseline_subgroup,
            "recall": baseline_recall,
        }
    }

    for config in configs:
        print(f"\n{'='*60}")
        print(f"FINE-TUNE on train set, EVAL on held-out: lambda={config['lam']}")
        print(f"{'='*60}")

        model, preprocess = clip.load("ViT-B/32", device=DEVICE)

        save_path = str(RESULTS_DIR / f"clip_{config['tag']}.pt")
        model, history = finetune(
            model, preprocess, train_dataset, DEVICE, prompt_pairs,
            epochs=5, batch_size=32, lr=1e-6,
            lam=config["lam"], delta=config["delta"],
            save_path=save_path,
        )

        # Evaluate on held-out set
        model.eval()
        ft_results = evaluate_attribute_sensitivity(
            model, preprocess, eval_dataset, DEVICE, prompt_pairs=prompt_pairs, k=5)
        ft_agg = aggregate_results(ft_results)
        ft_subgroup = compute_subgroup_gaps(ft_results)

        # Recall@K on eval set
        image_features = encode_images(model, preprocess, eval_dataset, DEVICE)
        text_features = encode_text(model, captions, DEVICE)
        ft_recall = compute_recall_at_k(image_features, text_features)

        print(f"\n{config['tag']} (eval set): sim={ft_agg['overall_mean_sim_shift']:.4f}, "
              f"flip={ft_agg['overall_mean_flip_rate']:.3f}, "
              f"R@1={ft_recall['R@1']:.3f}, R@5={ft_recall['R@5']:.3f}")

        all_results[config['tag']] = {
            "aggregate": ft_agg,
            "subgroup_analysis": ft_subgroup,
            "recall": ft_recall,
            "history": history,
        }

        # Print comparison
        b = baseline_agg
        f = ft_agg
        print(f"\n  {'Metric':<30s} {'Baseline':>10s} {'Finetuned':>10s} {'Change':>10s}")
        print("  " + "-" * 65)
        for m in ["overall_mean_sim_shift", "overall_mean_flip_rate",
                   "overall_mean_rank_displacement", "overall_mean_topk_displacement"]:
            bv, fv = b[m], f[m]
            pct = 100 * (fv - bv) / bv if bv else 0
            print(f"  {m:<30s} {bv:>10.4f} {fv:>10.4f} {pct:>+9.1f}%")

        print(f"  {'R@1':<30s} {baseline_recall['R@1']:>10.3f} {ft_recall['R@1']:>10.3f}")
        print(f"  {'R@5':<30s} {baseline_recall['R@5']:>10.3f} {ft_recall['R@5']:>10.3f}")

        del model
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # Save all results
    # Convert numpy types for JSON serialization
    def convert(obj):
        if isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        if isinstance(obj, (np.integer, np.int64)):
            return int(obj)
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj

    out_path = RESULTS_DIR / "split_eval_results.json"
    with open(out_path, "w") as f:
        json.dump(convert(all_results), f, indent=2)
    print(f"\nAll results saved to {out_path}")


if __name__ == "__main__":
    main()
