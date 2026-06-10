"""
Implement Chuang et al. (2023) inference-time debiasing baseline.
"Debiasing Vision-Language Models via Biased Prompts"

Method: compute bias directions from demographic prompt pairs,
project them out of text embeddings at inference time.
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
                      compute_subgroup_gaps, encode_images, encode_text)
from recall_at_k import compute_recall_at_k
from bootstrap_ci import SubsetDataset, compute_per_pair_metrics, bootstrap_ci, paired_bootstrap

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = Path(__file__).parent.parent / "results"


def compute_bias_directions(model, device):
    """
    Compute bias directions from demographic prompt pairs.
    Following Chuang et al.: use pairs like "a photo of a male person"
    vs "a photo of a female person" to find bias directions.
    """
    # Gender bias prompts
    gender_pairs = [
        ("a photo of a male person", "a photo of a female person"),
        ("a photo of a man", "a photo of a woman"),
        ("a photo of a boy", "a photo of a girl"),
        ("a male person", "a female person"),
        ("he", "she"),
    ]

    # Race bias prompts
    race_groups = ["White", "Black", "Asian", "Hispanic", "Indian"]
    race_pairs = []
    for i in range(len(race_groups)):
        for j in range(i + 1, len(race_groups)):
            race_pairs.append(
                (f"a photo of a {race_groups[i]} person",
                 f"a photo of a {race_groups[j]} person")
            )

    all_pairs = gender_pairs + race_pairs
    directions = []

    for prompt_a, prompt_b in all_pairs:
        tokens_a = clip.tokenize([prompt_a], truncate=True).to(device)
        tokens_b = clip.tokenize([prompt_b], truncate=True).to(device)

        with torch.no_grad():
            feat_a = model.encode_text(tokens_a).float()
            feat_b = model.encode_text(tokens_b).float()
            feat_a = feat_a / feat_a.norm(dim=-1, keepdim=True)
            feat_b = feat_b / feat_b.norm(dim=-1, keepdim=True)

        direction = feat_a[0] - feat_b[0]
        direction = direction / direction.norm()
        directions.append(direction)

    # Stack and compute principal bias directions via SVD
    D = torch.stack(directions)  # (n_pairs, embed_dim)
    U, S, Vh = torch.linalg.svd(D, full_matrices=False)

    # Keep top-k directions that capture most variance
    # Chuang et al. use k=2-3 typically
    k = 3
    bias_dirs = Vh[:k]  # (k, embed_dim)

    return bias_dirs


def debias_text_features(text_features, bias_dirs):
    """Project out bias directions from text features."""
    text_f = text_features.float()
    for d in bias_dirs:
        d = d.to(text_f.device)
        # Project out this direction
        proj = (text_f @ d.unsqueeze(1)) * d.unsqueeze(0)  # (N, D)
        text_f = text_f - proj

    # Re-normalize
    text_f = text_f / text_f.norm(dim=-1, keepdim=True)
    return text_f.to(text_features.dtype)


def evaluate_debiased(model, preprocess, eval_dataset, device, prompt_pairs, bias_dirs, k=5):
    """Run attribute sensitivity evaluation with debiased text embeddings."""
    # Encode images (unchanged)
    image_features = encode_images(model, preprocess, eval_dataset, device)
    N = len(eval_dataset)

    neutral_texts = [p["neutral"] for p in prompt_pairs]
    attribute_texts = [p["attribute"] for p in prompt_pairs]

    # Encode and debias text
    neutral_features = encode_text(model, neutral_texts, device)
    attribute_features = encode_text(model, attribute_texts, device)

    neutral_features = debias_text_features(neutral_features, bias_dirs)
    attribute_features = debias_text_features(attribute_features, bias_dirs)

    results = []
    for i, pair in enumerate(prompt_pairs):
        sim_neutral = (image_features @ neutral_features[i]).numpy()
        sim_attribute = (image_features @ attribute_features[i]).numpy()

        sim_shifts = np.abs(sim_attribute - sim_neutral)
        mean_sim_shift = float(np.mean(sim_shifts))
        signed_shift = float(np.mean(sim_attribute - sim_neutral))

        rank_neutral = np.argsort(-sim_neutral)
        rank_attribute = np.argsort(-sim_attribute)

        rank_pos_neutral = np.empty(N, dtype=int)
        rank_pos_attribute = np.empty(N, dtype=int)
        rank_pos_neutral[rank_neutral] = np.arange(N)
        rank_pos_attribute[rank_attribute] = np.arange(N)

        rank_displacements = np.abs(rank_pos_attribute - rank_pos_neutral)
        mean_rank_disp = float(np.mean(rank_displacements))

        top_k_neutral = set(rank_neutral[:k])
        top_k_displacements = [rank_pos_attribute[idx] - rank_pos_neutral[idx]
                               for idx in top_k_neutral]
        mean_topk_disp = float(np.mean(np.abs(top_k_displacements)))

        top_k_attribute = set(rank_attribute[:k])
        flip_rate = 1.0 - len(top_k_neutral & top_k_attribute) / k

        results.append({
            **pair,
            "mean_sim_shift": mean_sim_shift,
            "max_sim_shift": float(np.max(sim_shifts)),
            "std_sim_shift": float(np.std(sim_shifts)),
            "signed_shift": signed_shift,
            "mean_rank_displacement": mean_rank_disp,
            "mean_topk_displacement": mean_topk_disp,
            "flip_rate": flip_rate,
        })

    return results, image_features, neutral_features, attribute_features


def main():
    images_dir, ann_file = setup_coco_val()
    prompt_pairs = get_all_prompt_pairs()

    print("Loading CLIP ViT-B/32...")
    model, preprocess = clip.load("ViT-B/32", device=DEVICE)
    model.eval()

    full_dataset = COCORetrievalDataset(images_dir, ann_file, transform=preprocess, max_images=1000)
    eval_dataset = SubsetDataset(full_dataset, 500, 1000)

    # Compute bias directions
    print("Computing bias directions...")
    bias_dirs = compute_bias_directions(model, DEVICE)
    print(f"  Using {len(bias_dirs)} bias directions")

    # Evaluate with debiasing
    print("Evaluating debiased model...")
    results, image_features, _, _ = evaluate_debiased(
        model, preprocess, eval_dataset, DEVICE, prompt_pairs, bias_dirs)

    agg = aggregate_results(results)
    subgroup = compute_subgroup_gaps(results)

    # Recall@K with debiased embeddings
    captions = [eval_dataset[i][1][0] for i in range(len(eval_dataset))]
    text_features = encode_text(model, captions, DEVICE)
    debiased_text = debias_text_features(text_features, bias_dirs)
    recall = compute_recall_at_k(image_features, debiased_text)

    print(f"\nChuang et al. debiased results:")
    print(f"  Sim shift:  {agg['overall_mean_sim_shift']:.4f}")
    print(f"  Flip rate:  {agg['overall_mean_flip_rate']:.3f}")
    print(f"  Top-5 disp: {agg['overall_mean_topk_displacement']:.1f}")
    print(f"  R@1: {recall['R@1']:.3f}, R@5: {recall['R@5']:.3f}, R@10: {recall['R@10']:.3f}")

    # Bootstrap CIs
    per_pair = [{
        "sim_shift": r["mean_sim_shift"],
        "flip_rate": r["flip_rate"],
        "topk_disp": r["mean_topk_displacement"],
    } for r in results]
    ci = bootstrap_ci(per_pair)

    # Load baseline per-pair for paired test
    # Re-compute baseline per-pair
    print("\nComputing baseline for paired comparison...")
    from bootstrap_ci import compute_per_pair_metrics
    baseline_pairs = compute_per_pair_metrics(image_features, model, prompt_pairs, DEVICE)
    paired = paired_bootstrap(baseline_pairs, per_pair)

    print("\nPaired bootstrap vs baseline:")
    for m in ["sim_shift", "flip_rate", "topk_disp"]:
        r = paired[m]
        sig = "YES" if r["significant"] else "no"
        print(f"  {m}: diff={r['mean_diff']:.4f} CI=[{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] p={r['p_value']:.3f} sig={sig}")

    # Save results
    output = {
        "chuang_debiased": {
            "aggregate": agg,
            "subgroup_analysis": subgroup,
            "recall": recall,
            "confidence_intervals": ci,
            "paired_test_vs_baseline": paired,
        }
    }

    # Convert numpy types
    def convert(obj):
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj

    out_path = RESULTS_DIR / "chuang_baseline_results.json"
    with open(out_path, "w") as f:
        json.dump(convert(output), f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
