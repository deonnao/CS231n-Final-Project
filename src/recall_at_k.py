"""
Compute Recall@K for baseline and fine-tuned models.
Measures whether the correct caption's image is retrieved in the top-K results.
Uses MSCOCO captions as ground truth for image-text retrieval.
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
from evaluate import encode_images, encode_text, load_clip_model
from finetune import convert_models_to_fp32

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = Path(__file__).parent.parent / "results"


def compute_recall_at_k(image_features, text_features, ks=[1, 5, 10]):
    """
    Text-to-image retrieval: for each text, find the matching image.
    image_features: (N, D), text_features: (N, D) where text[i] matches image[i].
    Returns dict of Recall@K values.
    """
    # Similarity matrix: (N_text x N_image)
    sims = (text_features @ image_features.T).numpy()
    N = sims.shape[0]

    recalls = {}
    for k in ks:
        # For each text query, check if the correct image is in top-k
        correct = 0
        for i in range(N):
            top_k_indices = np.argsort(-sims[i])[:k]
            if i in top_k_indices:
                correct += 1
        recalls[f"R@{k}"] = correct / N

    return recalls


def eval_recall(model, preprocess, device, max_images=500, tag="baseline"):
    """Evaluate Recall@K for a model."""
    images_dir, ann_file = setup_coco_val()
    dataset = COCORetrievalDataset(images_dir, ann_file, transform=preprocess,
                                    max_images=max_images)

    # Encode images
    image_features = encode_images(model, preprocess, dataset, device)

    # Use first caption for each image as the query
    captions = [dataset[i][1][0] for i in range(len(dataset))]
    text_features = encode_text(model, captions, device)

    recalls = compute_recall_at_k(image_features, text_features, ks=[1, 5, 10])
    print(f"  {tag}: R@1={recalls['R@1']:.3f}, R@5={recalls['R@5']:.3f}, R@10={recalls['R@10']:.3f}")
    return recalls


def main():
    results = {}

    # Baseline ViT-B/32
    print("Evaluating Recall@K for baseline ViT-B/32...")
    model, preprocess, device = load_clip_model("ViT-B/32")
    results["baseline_vitb32"] = eval_recall(model, preprocess, device, max_images=500, tag="baseline_vitb32")
    del model

    # Baseline ViT-L/14
    print("Evaluating Recall@K for baseline ViT-L/14...")
    model, preprocess, device = load_clip_model("ViT-L/14")
    results["baseline_vitl14"] = eval_recall(model, preprocess, device, max_images=500, tag="baseline_vitl14")
    del model

    # Fine-tuned models
    ft_models = sorted(RESULTS_DIR.glob("clip_lam*_d0_*.pt"))
    for mf in ft_models:
        tag = mf.stem.replace("clip_", "ft_")
        print(f"Evaluating Recall@K for {tag}...")
        model, preprocess = clip.load("ViT-B/32", device=DEVICE)
        convert_models_to_fp32(model)
        state_dict = torch.load(str(mf), map_location=DEVICE, weights_only=True)
        model.load_state_dict(state_dict)
        model.eval()
        results[tag] = eval_recall(model, preprocess, DEVICE, max_images=500, tag=tag)
        del model

    # Save
    out_path = RESULTS_DIR / "recall_at_k.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved to {out_path}")

    # Print summary table
    print(f"\n{'Model':<35s} {'R@1':>6s} {'R@5':>6s} {'R@10':>6s}")
    print("-" * 55)
    for tag, r in results.items():
        print(f"{tag:<35s} {r['R@1']:>6.3f} {r['R@5']:>6.3f} {r['R@10']:>6.3f}")


if __name__ == "__main__":
    main()
