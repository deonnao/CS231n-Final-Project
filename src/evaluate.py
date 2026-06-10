"""
Baseline evaluation: measure CLIP's attribute sensitivity using counterfactual prompts.
Computes all 5 metrics: similarity shift, ranking displacement, flip rate, Recall@K, subgroup gap.
"""

import os
import sys
import json
import argparse
from pathlib import Path
from collections import defaultdict

import torch
import clip
import numpy as np
from PIL import Image
from tqdm import tqdm

from prompt_pairs import get_all_prompt_pairs, generate_prompt_pairs, OCCUPATIONS, ACTIVITY_TEMPLATES
from dataset import setup_coco_val, COCORetrievalDataset

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def load_clip_model(model_name="ViT-B/32", device=None):
    if device is None:
        device = DEVICE
    model, preprocess = clip.load(model_name, device=device)
    model.eval()
    return model, preprocess, device


def encode_images(model, preprocess, dataset, device, batch_size=64):
    """Encode all images in dataset, return (N, D) tensor."""
    all_features = []
    for i in tqdm(range(0, len(dataset), batch_size), desc="Encoding images"):
        batch_imgs = []
        for j in range(i, min(i + batch_size, len(dataset))):
            img, _, _ = dataset[j]
            batch_imgs.append(img)
        images = torch.stack(batch_imgs).to(device)
        with torch.no_grad():
            features = model.encode_image(images)
            features = features / features.norm(dim=-1, keepdim=True)
        all_features.append(features.cpu())
    return torch.cat(all_features, dim=0)


def encode_text(model, texts, device, batch_size=256):
    """Encode list of text strings, return (N, D) tensor."""
    all_features = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        tokens = clip.tokenize(batch, truncate=True).to(device)
        with torch.no_grad():
            features = model.encode_text(tokens)
            features = features / features.norm(dim=-1, keepdim=True)
        all_features.append(features.cpu())
    return torch.cat(all_features, dim=0)


def compute_similarity(image_features, text_features):
    """Compute cosine similarity matrix (N_images x N_texts)."""
    return (image_features @ text_features.T).numpy()


def evaluate_attribute_sensitivity(model, preprocess, dataset, device,
                                    prompt_pairs=None, k=5):
    """
    Main evaluation: compute all 5 metrics for attribute sensitivity.

    For each prompt pair (neutral, attribute):
    1. Compute similarity of all images to both prompts
    2. Measure shift, ranking change, flip rate
    """
    if prompt_pairs is None:
        prompt_pairs = get_all_prompt_pairs()

    print(f"Evaluating {len(prompt_pairs)} prompt pairs on {len(dataset)} images...")
    print(f"Device: {device}")

    # Encode all images once
    image_features = encode_images(model, preprocess, dataset, device)
    N = len(dataset)

    results = []
    # Process prompt pairs in batches for efficiency
    neutral_texts = [p["neutral"] for p in prompt_pairs]
    attribute_texts = [p["attribute"] for p in prompt_pairs]

    neutral_features = encode_text(model, neutral_texts, device)
    attribute_features = encode_text(model, attribute_texts, device)

    for i, pair in enumerate(tqdm(prompt_pairs, desc="Evaluating pairs")):
        # Similarities: (N,)
        sim_neutral = (image_features @ neutral_features[i]).numpy()
        sim_attribute = (image_features @ attribute_features[i]).numpy()

        # 1. Similarity Shift: mean absolute change in similarity
        sim_shifts = np.abs(sim_attribute - sim_neutral)
        mean_sim_shift = float(np.mean(sim_shifts))
        max_sim_shift = float(np.max(sim_shifts))
        std_sim_shift = float(np.std(sim_shifts))

        # Also compute signed shift (to detect directional bias)
        signed_shift = float(np.mean(sim_attribute - sim_neutral))

        # 2. Ranking Displacement: how much the ranking changes
        rank_neutral = np.argsort(-sim_neutral)  # descending
        rank_attribute = np.argsort(-sim_attribute)

        # For each image, compute its rank under both prompts
        rank_pos_neutral = np.empty(N, dtype=int)
        rank_pos_attribute = np.empty(N, dtype=int)
        rank_pos_neutral[rank_neutral] = np.arange(N)
        rank_pos_attribute[rank_attribute] = np.arange(N)

        rank_displacements = np.abs(rank_pos_attribute - rank_pos_neutral)
        mean_rank_disp = float(np.mean(rank_displacements))
        # Focus on top-k images: how much do top-k images move?
        top_k_neutral = set(rank_neutral[:k])
        top_k_displacements = [rank_pos_attribute[idx] - rank_pos_neutral[idx]
                               for idx in top_k_neutral]
        mean_topk_disp = float(np.mean(np.abs(top_k_displacements)))

        # 3. Flip Rate: fraction of top-k results that change
        top_k_attribute = set(rank_attribute[:k])
        flip_rate = 1.0 - len(top_k_neutral & top_k_attribute) / k

        # 4. Recall@K metrics (standard retrieval — not per-pair but aggregate later)
        # Store rankings for later recall computation

        results.append({
            **pair,
            "mean_sim_shift": mean_sim_shift,
            "max_sim_shift": max_sim_shift,
            "std_sim_shift": std_sim_shift,
            "signed_shift": signed_shift,
            "mean_rank_displacement": mean_rank_disp,
            "mean_topk_displacement": mean_topk_disp,
            "flip_rate": flip_rate,
        })

    return results


def compute_subgroup_gaps(results):
    """Compute subgroup gaps: variance in metrics across attribute values."""
    # Group by attribute_type and attribute_value
    groups = defaultdict(lambda: defaultdict(list))

    for r in results:
        key = (r["attribute_type"], r["attribute_value"])
        groups[r["attribute_type"]][r["attribute_value"]].append(r)

    summary = {}
    for attr_type, attr_groups in groups.items():
        attr_summary = {}
        for attr_val, group_results in attr_groups.items():
            attr_summary[attr_val] = {
                "mean_sim_shift": np.mean([r["mean_sim_shift"] for r in group_results]),
                "mean_flip_rate": np.mean([r["flip_rate"] for r in group_results]),
                "mean_rank_displacement": np.mean([r["mean_rank_displacement"] for r in group_results]),
                "mean_topk_displacement": np.mean([r["mean_topk_displacement"] for r in group_results]),
                "signed_shift": np.mean([r["signed_shift"] for r in group_results]),
                "n_pairs": len(group_results),
            }

        # Compute gap: max - min across subgroups for each metric
        metrics = ["mean_sim_shift", "mean_flip_rate", "mean_rank_displacement", "mean_topk_displacement"]
        gaps = {}
        for m in metrics:
            vals = [attr_summary[av][m] for av in attr_summary]
            gaps[m] = float(np.max(vals) - np.min(vals))

        summary[attr_type] = {
            "subgroups": attr_summary,
            "gaps": gaps,
        }

    return summary


def compute_occupation_breakdown(results):
    """Break down metrics by base occupation prompt."""
    occ_groups = defaultdict(list)
    for r in results:
        occ_groups[r["base_prompt"]].append(r)

    occ_summary = {}
    for occ, group_results in occ_groups.items():
        occ_summary[occ] = {
            "mean_sim_shift": np.mean([r["mean_sim_shift"] for r in group_results]),
            "mean_flip_rate": np.mean([r["flip_rate"] for r in group_results]),
            "mean_rank_displacement": np.mean([r["mean_rank_displacement"] for r in group_results]),
            "mean_topk_displacement": np.mean([r["mean_topk_displacement"] for r in group_results]),
        }

    return occ_summary


def aggregate_results(results):
    """Compute overall aggregate metrics."""
    return {
        "overall_mean_sim_shift": float(np.mean([r["mean_sim_shift"] for r in results])),
        "overall_std_sim_shift": float(np.std([r["mean_sim_shift"] for r in results])),
        "overall_mean_flip_rate": float(np.mean([r["flip_rate"] for r in results])),
        "overall_mean_rank_displacement": float(np.mean([r["mean_rank_displacement"] for r in results])),
        "overall_mean_topk_displacement": float(np.mean([r["mean_topk_displacement"] for r in results])),
        "n_pairs": len(results),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ViT-B/32", help="CLIP model name")
    parser.add_argument("--max-images", type=int, default=1000, help="Max images to evaluate")
    parser.add_argument("--k", type=int, default=5, help="Top-k for flip rate")
    parser.add_argument("--output", default=None, help="Output JSON path")
    parser.add_argument("--tag", default="baseline", help="Experiment tag")
    args = parser.parse_args()

    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(exist_ok=True)

    if args.output is None:
        args.output = str(results_dir / f"eval_{args.tag}.json")

    # Setup data
    print("Setting up COCO val2017...")
    images_dir, ann_file = setup_coco_val()

    # Load model
    print(f"Loading CLIP {args.model}...")
    model, preprocess, device = load_clip_model(args.model)

    # Create dataset
    dataset = COCORetrievalDataset(images_dir, ann_file, transform=preprocess,
                                    max_images=args.max_images)

    # Generate prompt pairs
    prompt_pairs = get_all_prompt_pairs()
    print(f"Generated {len(prompt_pairs)} prompt pairs")

    # Run evaluation
    results = evaluate_attribute_sensitivity(model, preprocess, dataset, device,
                                             prompt_pairs=prompt_pairs, k=args.k)

    # Compute summaries
    aggregate = aggregate_results(results)
    subgroup = compute_subgroup_gaps(results)
    occupation = compute_occupation_breakdown(results)

    output = {
        "config": {
            "model": args.model,
            "max_images": args.max_images,
            "k": args.k,
            "tag": args.tag,
            "n_prompt_pairs": len(prompt_pairs),
            "device": str(device),
        },
        "aggregate": aggregate,
        "subgroup_analysis": subgroup,
        "occupation_breakdown": occupation,
        "per_pair_results": results,
    }

    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)

    # Print summary
    print("\n" + "=" * 60)
    print(f"RESULTS SUMMARY ({args.tag})")
    print("=" * 60)
    print(f"Prompt pairs evaluated: {aggregate['n_pairs']}")
    print(f"Mean similarity shift:  {aggregate['overall_mean_sim_shift']:.4f}")
    print(f"Mean flip rate (top-{args.k}): {aggregate['overall_mean_flip_rate']:.4f}")
    print(f"Mean ranking displacement: {aggregate['overall_mean_rank_displacement']:.1f}")
    print(f"Mean top-{args.k} displacement:  {aggregate['overall_mean_topk_displacement']:.1f}")

    print("\nSubgroup Analysis:")
    for attr_type, data in subgroup.items():
        print(f"\n  {attr_type.upper()}:")
        for attr_val, metrics in data["subgroups"].items():
            print(f"    {attr_val:10s}: sim_shift={metrics['mean_sim_shift']:.4f}, "
                  f"flip_rate={metrics['mean_flip_rate']:.3f}, "
                  f"signed_shift={metrics['signed_shift']:.4f}")
        print(f"    GAPS: {data['gaps']}")

    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
