"""
Compute bootstrap confidence intervals for attribute sensitivity metrics.
Re-runs evaluation to get per-pair results, then bootstraps over prompt pairs.
Also re-runs ViT-L/14 baseline on the held-out eval set (500-999).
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
from evaluate import encode_images, encode_text
from recall_at_k import compute_recall_at_k

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = Path(__file__).parent.parent / "results"


class SubsetDataset:
    def __init__(self, dataset, start, end):
        self.dataset = dataset
        self.start = start
        self.end = end
        self.images_dir = dataset.images_dir
        self.samples = dataset.samples[start:end]
    def __len__(self):
        return self.end - self.start
    def __getitem__(self, idx):
        return self.dataset[self.start + idx]


def compute_per_pair_metrics(image_features, model, prompt_pairs, device, k=5):
    """Compute metrics for each prompt pair individually. Returns list of dicts."""
    neutral_texts = [p["neutral"] for p in prompt_pairs]
    attribute_texts = [p["attribute"] for p in prompt_pairs]

    neutral_features = encode_text(model, neutral_texts, device)
    attribute_features = encode_text(model, attribute_texts, device)

    N = image_features.shape[0]
    per_pair = []

    for i in range(len(prompt_pairs)):
        sim_n = (image_features @ neutral_features[i]).numpy()
        sim_a = (image_features @ attribute_features[i]).numpy()

        sim_shift = float(np.mean(np.abs(sim_a - sim_n)))

        rank_n = np.argsort(-sim_n)
        rank_a = np.argsort(-sim_a)
        top_k_n = set(rank_n[:k])
        top_k_a = set(rank_a[:k])
        flip_rate = 1.0 - len(top_k_n & top_k_a) / k

        rank_pos_n = np.empty(N, dtype=int)
        rank_pos_a = np.empty(N, dtype=int)
        rank_pos_n[rank_n] = np.arange(N)
        rank_pos_a[rank_a] = np.arange(N)
        topk_disp = float(np.mean([abs(rank_pos_a[idx] - rank_pos_n[idx]) for idx in top_k_n]))

        per_pair.append({
            "sim_shift": sim_shift,
            "flip_rate": flip_rate,
            "topk_disp": topk_disp,
            "attr_type": prompt_pairs[i]["attribute_type"],
            "attr_value": prompt_pairs[i]["attribute_value"],
        })

    return per_pair


def bootstrap_ci(per_pair, n_bootstrap=10000, ci=95):
    """Bootstrap confidence intervals over prompt pairs."""
    rng = np.random.default_rng(42)
    n = len(per_pair)
    alpha = (100 - ci) / 2

    metrics = ["sim_shift", "flip_rate", "topk_disp"]
    results = {}

    for m in metrics:
        vals = np.array([p[m] for p in per_pair])
        point = float(np.mean(vals))

        boot_means = np.array([
            np.mean(rng.choice(vals, size=n, replace=True))
            for _ in range(n_bootstrap)
        ])

        lo = float(np.percentile(boot_means, alpha))
        hi = float(np.percentile(boot_means, 100 - alpha))

        results[m] = {"mean": point, "ci_lo": lo, "ci_hi": hi}

    return results


def paired_bootstrap(baseline_pairs, finetuned_pairs, n_bootstrap=10000, ci=95):
    """Paired bootstrap: test whether finetuned is significantly lower than baseline."""
    rng = np.random.default_rng(42)
    n = len(baseline_pairs)
    alpha = (100 - ci) / 2

    metrics = ["sim_shift", "flip_rate", "topk_disp"]
    results = {}

    for m in metrics:
        base_vals = np.array([p[m] for p in baseline_pairs])
        ft_vals = np.array([p[m] for p in finetuned_pairs])
        diffs = base_vals - ft_vals  # positive = improvement

        point_diff = float(np.mean(diffs))

        boot_diffs = np.array([
            np.mean(rng.choice(diffs, size=n, replace=True))
            for _ in range(n_bootstrap)
        ])

        lo = float(np.percentile(boot_diffs, alpha))
        hi = float(np.percentile(boot_diffs, 100 - alpha))
        p_value = float(np.mean(boot_diffs <= 0))  # fraction where no improvement

        results[m] = {
            "mean_diff": point_diff,
            "ci_lo": lo,
            "ci_hi": hi,
            "p_value": p_value,
            "significant": lo > 0,  # True if CI excludes 0
        }

    return results


def main():
    images_dir, ann_file = setup_coco_val()
    prompt_pairs = get_all_prompt_pairs()

    full_dataset = COCORetrievalDataset(images_dir, ann_file, transform=None, max_images=1000)

    # We need to load models to get preprocess
    print("=" * 60)
    print("Loading baseline ViT-B/32...")
    model_b32, preprocess_b32 = clip.load("ViT-B/32", device=DEVICE)
    model_b32.eval()

    # Create preprocessed dataset
    full_clip = COCORetrievalDataset(images_dir, ann_file, transform=preprocess_b32, max_images=1000)
    eval_clip = SubsetDataset(full_clip, 500, 1000)

    # Encode images once (image encoder is frozen across all models)
    print("Encoding eval images...")
    image_features = encode_images(model_b32, preprocess_b32, eval_clip, DEVICE)

    # Baseline per-pair metrics
    print("Computing baseline per-pair metrics...")
    baseline_pairs = compute_per_pair_metrics(image_features, model_b32, prompt_pairs, DEVICE)
    baseline_ci = bootstrap_ci(baseline_pairs)
    print(f"  Baseline CIs: {baseline_ci}")

    del model_b32
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # Fine-tuned models
    all_cis = {"baseline": baseline_ci}
    all_per_pair = {"baseline": baseline_pairs}
    paired_tests = {}

    for tag, pt_file in [("split_lam0.5", "clip_split_lam0.5.pt"),
                          ("split_lam1.0", "clip_split_lam1.0.pt")]:
        pt_path = RESULTS_DIR / pt_file
        if not pt_path.exists():
            print(f"  Skipping {tag} (checkpoint not found)")
            continue

        print(f"\nLoading {tag}...")
        model, _ = clip.load("ViT-B/32", device=DEVICE)
        model.load_state_dict(torch.load(pt_path, map_location=DEVICE))
        model.eval()

        pairs = compute_per_pair_metrics(image_features, model, prompt_pairs, DEVICE)
        ci = bootstrap_ci(pairs)
        all_cis[tag] = ci
        all_per_pair[tag] = pairs
        print(f"  {tag} CIs: {ci}")

        # Paired bootstrap test vs baseline
        pt = paired_bootstrap(baseline_pairs, pairs)
        paired_tests[tag] = pt
        print(f"  Paired test vs baseline:")
        for m in ["sim_shift", "flip_rate", "topk_disp"]:
            r = pt[m]
            sig = "YES" if r["significant"] else "no"
            print(f"    {m}: diff={r['mean_diff']:.4f} CI=[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] p={r['p_value']:.3f} sig={sig}")

        del model
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

    # ViT-L/14 on held-out eval set
    print("\n" + "=" * 60)
    print("Running ViT-L/14 on held-out eval set (500-999)...")
    model_l14, preprocess_l14 = clip.load("ViT-L/14", device=DEVICE)
    model_l14.eval()

    full_clip_l14 = COCORetrievalDataset(images_dir, ann_file, transform=preprocess_l14, max_images=1000)
    eval_clip_l14 = SubsetDataset(full_clip_l14, 500, 1000)

    print("Encoding eval images with ViT-L/14...")
    image_features_l14 = encode_images(model_l14, preprocess_l14, eval_clip_l14, DEVICE)

    l14_pairs = compute_per_pair_metrics(image_features_l14, model_l14, prompt_pairs, DEVICE)
    l14_ci = bootstrap_ci(l14_pairs)
    all_cis["baseline_vitl14"] = l14_ci
    print(f"  ViT-L/14 CIs: {l14_ci}")

    # Also compute Recall@K for ViT-L/14 on held-out set
    captions = [eval_clip_l14[i][1][0] for i in range(len(eval_clip_l14))]
    text_features_l14 = encode_text(model_l14, captions, DEVICE)
    l14_recall = compute_recall_at_k(image_features_l14, text_features_l14)
    print(f"  ViT-L/14 Recall@K (held-out): {l14_recall}")

    del model_l14
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # Save all results
    output = {
        "confidence_intervals": all_cis,
        "paired_tests": paired_tests,
        "vitl14_held_out": {
            "aggregate": {
                "overall_mean_sim_shift": l14_ci["sim_shift"]["mean"],
                "overall_mean_flip_rate": l14_ci["flip_rate"]["mean"],
                "overall_mean_topk_displacement": l14_ci["topk_disp"]["mean"],
            },
            "recall": l14_recall,
        },
    }

    out_path = RESULTS_DIR / "bootstrap_results.json"
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {out_path}")

    # Print summary table
    print("\n" + "=" * 60)
    print("BOOTSTRAP 95% CONFIDENCE INTERVALS")
    print("=" * 60)
    print(f"{'Model':<20s} {'Metric':<15s} {'Mean':>8s} {'95% CI':>20s}")
    print("-" * 65)
    for tag in ["baseline", "split_lam0.5", "split_lam1.0", "baseline_vitl14"]:
        if tag not in all_cis:
            continue
        for m in ["sim_shift", "flip_rate", "topk_disp"]:
            ci = all_cis[tag][m]
            print(f"{tag:<20s} {m:<15s} {ci['mean']:>8.4f} [{ci['ci_lo']:.4f}, {ci['ci_hi']:.4f}]")
        print()


if __name__ == "__main__":
    main()
