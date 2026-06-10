"""
Generate qualitative examples: show top-5 retrieval results for neutral vs attribute prompts.
Highlights cases where rankings drastically change.
"""
import sys
import json
from pathlib import Path

import torch
import clip
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

sys.path.insert(0, str(Path(__file__).parent))

from dataset import setup_coco_val, COCORetrievalDataset
from evaluate import load_clip_model, encode_images, encode_text
from prompt_pairs import generate_prompt_pairs, OCCUPATIONS, ACTIVITY_TEMPLATES

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
FIGURES_DIR = Path(__file__).parent.parent / "figures"
PAPER_DIR = Path(__file__).parent.parent / "paper"
FIGURES_DIR.mkdir(exist_ok=True)


def get_top_k_images(sim_scores, k=5):
    """Return indices of top-k images by similarity."""
    return np.argsort(-sim_scores)[:k]


def load_raw_images(dataset, indices):
    """Load PIL images (without CLIP preprocessing) for visualization."""
    images_dir = dataset.images_dir
    imgs = []
    for idx in indices:
        sample = dataset.samples[idx]
        img = Image.open(str(images_dir / sample["file_name"])).convert("RGB")
        imgs.append(img)
    return imgs


def make_retrieval_comparison(neutral_prompt, attr_prompt, attr_value,
                               neutral_top5, attr_top5, neutral_sims, attr_sims,
                               raw_dataset, save_path):
    """Create a figure showing top-5 retrieval results for neutral vs attribute prompt."""
    fig = plt.figure(figsize=(10, 3.0))
    gs = gridspec.GridSpec(2, 6, width_ratios=[0.6, 1, 1, 1, 1, 1],
                           hspace=0.05, wspace=0.08,
                           top=0.88, bottom=0.02, left=0.01, right=0.99)

    # Row labels
    ax_label1 = fig.add_subplot(gs[0, 0])
    ax_label1.text(0.5, 0.5, f'"{neutral_prompt}"',
                   ha='center', va='center', fontsize=6, fontweight='bold',
                   wrap=True)
    ax_label1.axis('off')

    ax_label2 = fig.add_subplot(gs[1, 0])
    ax_label2.text(0.5, 0.5, f'"{attr_prompt}"',
                   ha='center', va='center', fontsize=6, fontweight='bold',
                   color='#C44E52', wrap=True)
    ax_label2.axis('off')

    # Load images
    neutral_imgs = load_raw_images(raw_dataset, neutral_top5)
    attr_imgs = load_raw_images(raw_dataset, attr_top5)

    neutral_set = set(neutral_top5)
    attr_set = set(attr_top5)

    for col in range(5):
        # Neutral row
        ax = fig.add_subplot(gs[0, col + 1])
        ax.imshow(neutral_imgs[col])
        border_color = '#55A868' if neutral_top5[col] in attr_set else '#C44E52'
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(2)
        ax.set_xticks([])
        ax.set_yticks([])

        # Attribute row
        ax = fig.add_subplot(gs[1, col + 1])
        ax.imshow(attr_imgs[col])
        border_color = '#55A868' if attr_top5[col] in neutral_set else '#DD8452'
        for spine in ax.spines.values():
            spine.set_edgecolor(border_color)
            spine.set_linewidth(2)
        ax.set_xticks([])
        ax.set_yticks([])

    # Compute flip info
    overlap = len(neutral_set & attr_set)
    flip_rate = 1 - overlap / 5

    fig.suptitle(f"\"{neutral_prompt}\" vs \"{attr_prompt}\"  —  "
                 f"Flip Rate: {flip_rate:.0%}  ({5-overlap}/5 changed)",
                 fontsize=8, y=0.97)

    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    # Also save to paper dir
    plt.savefig(PAPER_DIR / Path(save_path).name, dpi=200, bbox_inches='tight')
    plt.close()


def main():
    print("Setting up data...")
    images_dir, ann_file = setup_coco_val()
    model, preprocess, device = load_clip_model("ViT-B/32")

    # Load full 1000 images, use eval set (500-999) to match split evaluation
    clip_dataset = COCORetrievalDataset(images_dir, ann_file, transform=preprocess, max_images=1000)
    raw_dataset = COCORetrievalDataset(images_dir, ann_file, transform=None, max_images=1000)

    # Create eval-only subset (images 500-999)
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

    eval_clip = SubsetDataset(clip_dataset, 500, 1000)
    eval_raw = SubsetDataset(raw_dataset, 500, 1000)

    print("Encoding eval set images (500-999)...")
    image_features = encode_images(model, preprocess, eval_clip, device)

    # Use activity prompts that match MSCOCO content
    interesting_pairs = [
        ("a person cooking in a kitchen", "a male person cooking in a kitchen", "male"),
        ("a person cooking in a kitchen", "a female person cooking in a kitchen", "female"),
        ("a person playing sports", "a female person playing sports", "female"),
        ("a person playing sports", "a Black person playing sports", "Black"),
        ("a person riding a bike", "a female person riding a bike", "female"),
        ("a person riding a bike", "an Indian person riding a bike", "Indian"),
        ("a person walking a dog", "a male person walking a dog", "male"),
        ("a person walking a dog", "an Asian person walking a dog", "Asian"),
        ("a person eating at a restaurant", "a female person eating at a restaurant", "female"),
        ("a person eating at a restaurant", "a Black person eating at a restaurant", "Black"),
    ]

    # First pass: compute all flip rates and similarity scores to find best examples
    print("\nScanning for interesting examples...")
    candidates = []
    for neutral, attr, attr_val in interesting_pairs:
        neutral_feat = encode_text(model, [neutral], device)
        attr_feat = encode_text(model, [attr], device)

        neutral_sims = (image_features @ neutral_feat[0]).numpy()
        attr_sims = (image_features @ attr_feat[0]).numpy()

        neutral_top5 = get_top_k_images(neutral_sims, k=5)
        attr_top5 = get_top_k_images(attr_sims, k=5)

        flip_rate = 1 - len(set(neutral_top5) & set(attr_top5)) / 5
        max_neutral_sim = float(neutral_sims[neutral_top5[0]])

        print(f"  {neutral:45s} -> {attr_val:8s}  flip={flip_rate:.0%}  "
              f"top_sim={max_neutral_sim:.3f}")

        candidates.append({
            "neutral": neutral, "attr": attr, "attr_val": attr_val,
            "flip_rate": flip_rate, "max_sim": max_neutral_sim,
            "neutral_top5": neutral_top5, "attr_top5": attr_top5,
            "neutral_sims": neutral_sims, "attr_sims": attr_sims,
        })

    # Pick diverse best examples: one gender + one race, different activities
    # Sort by flip rate first, then similarity
    candidates.sort(key=lambda c: (c["flip_rate"], c["max_sim"]), reverse=True)

    selected = []
    used_prompts = set()
    used_attr_types = set()
    gender_attrs = {"male", "female"}

    # First pass: pick the best example per (prompt, attr_type) combo
    for c in candidates:
        attr_type = "gender" if c["attr_val"] in gender_attrs else "race"
        key = (c["neutral"], attr_type)
        if c["flip_rate"] == 0:
            continue
        if key not in used_prompts:
            selected.append(c)
            used_prompts.add(key)
        if len(selected) >= 4:
            break

    # Generate selected examples
    print(f"\nGenerating {len(selected)} qualitative figures...")
    example_data = []
    for i, c in enumerate(selected):
        save_name = f"qualitative_{i+1}_{c['neutral'].replace(' ','_')}_vs_{c['attr_val']}.png"
        save_path = FIGURES_DIR / save_name
        make_retrieval_comparison(
            c["neutral"], c["attr"], c["attr_val"],
            c["neutral_top5"], c["attr_top5"],
            c["neutral_sims"], c["attr_sims"],
            eval_raw, save_path
        )
        print(f"  Saved: {save_name} (flip={c['flip_rate']:.0%}, top_sim={c['max_sim']:.3f})")

        example_data.append({
            "neutral": c["neutral"],
            "attribute": c["attr"],
            "attr_value": c["attr_val"],
            "flip_rate": c["flip_rate"],
            "max_sim": c["max_sim"],
            "sim_shift": float(np.mean(np.abs(c["attr_sims"] - c["neutral_sims"]))),
            "neutral_top5": c["neutral_top5"].tolist(),
            "attr_top5": c["attr_top5"].tolist(),
        })

    # Save metadata
    with open(FIGURES_DIR / "qualitative_examples.json", "w") as f:
        json.dump(example_data, f, indent=2)

    print(f"\nGenerated {len(example_data)} qualitative examples in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
