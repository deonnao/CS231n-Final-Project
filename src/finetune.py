"""
Fine-tune CLIP with consistency regularization to mitigate attribute sensitivity.

L = L_CLIP + lambda * L_consistency
L_consistency = max(0, |cos(I, T_n) - cos(I, T_a)| - delta)
"""

import os
import sys
import json
import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import clip
import numpy as np
from PIL import Image
from tqdm import tqdm

from prompt_pairs import generate_prompt_pairs, OCCUPATIONS, ACTIVITY_TEMPLATES
from dataset import setup_coco_val, COCORetrievalDataset

DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


class ConsistencyDataset(Dataset):
    """Dataset that pairs images with counterfactual prompt pairs for training."""

    def __init__(self, coco_dataset, prompt_pairs):
        self.coco_dataset = coco_dataset
        self.prompt_pairs = prompt_pairs

    def __len__(self):
        return len(self.coco_dataset) * len(self.prompt_pairs)

    def __getitem__(self, idx):
        img_idx = idx // len(self.prompt_pairs)
        pair_idx = idx % len(self.prompt_pairs)

        image, captions, img_id = self.coco_dataset[img_idx]
        pair = self.prompt_pairs[pair_idx]

        return image, pair["neutral"], pair["attribute"], captions[0]


def clip_loss(logits_per_image, logits_per_text):
    """Standard CLIP contrastive loss (symmetric cross-entropy)."""
    labels = torch.arange(logits_per_image.shape[0], device=logits_per_image.device)
    loss_i = F.cross_entropy(logits_per_image, labels)
    loss_t = F.cross_entropy(logits_per_text, labels)
    return (loss_i + loss_t) / 2


def consistency_loss(image_features, neutral_features, attribute_features, delta=0.05):
    """
    Consistency regularization loss.
    L = max(0, |cos(I, T_n) - cos(I, T_a)| - delta)

    Penalizes disproportionate similarity shifts beyond a tolerance delta.
    """
    sim_neutral = F.cosine_similarity(image_features, neutral_features)
    sim_attribute = F.cosine_similarity(image_features, attribute_features)
    diff = torch.abs(sim_neutral - sim_attribute)
    loss = torch.clamp(diff - delta, min=0.0)
    return loss.mean()


def embedding_consistency_loss(neutral_features, attribute_features):
    """
    Direct embedding alignment: minimize distance between neutral and attribute
    text embeddings so that adding a demographic attribute doesn't dramatically
    shift the text representation.
    L = 1 - cos(T_n, T_a)
    """
    return (1.0 - F.cosine_similarity(neutral_features, attribute_features)).mean()


def combined_consistency_loss(image_features, neutral_features, attribute_features, delta=0.0):
    """
    Combined loss: image-level similarity consistency + text embedding alignment.
    """
    # Image-level: penalize shifts in image-text similarity
    sim_neutral = F.cosine_similarity(image_features, neutral_features)
    sim_attribute = F.cosine_similarity(image_features, attribute_features)
    diff = torch.abs(sim_neutral - sim_attribute)
    img_loss = torch.clamp(diff - delta, min=0.0).mean()

    # Text-level: encourage similar text embeddings
    text_loss = (1.0 - F.cosine_similarity(neutral_features, attribute_features)).mean()

    return img_loss + text_loss


def convert_models_to_fp32(model):
    """Convert model parameters to fp32 for training."""
    for p in model.parameters():
        p.data = p.data.float()
        if p.grad is not None:
            p.grad.data = p.grad.data.float()


def finetune(model, preprocess, dataset, device, prompt_pairs,
             epochs=5, batch_size=32, lr=1e-6, lam=0.5, delta=0.05,
             save_path=None):
    """
    Fine-tune CLIP text encoder with consistency regularization.
    Only fine-tunes text encoder projection layers (lightweight).
    """
    # Convert to fp32 for training on MPS
    convert_models_to_fp32(model)

    # Freeze image encoder, only train text encoder (last few layers)
    for param in model.visual.parameters():
        param.requires_grad = False

    # Freeze most of text encoder, only train last transformer block + projection
    for name, param in model.named_parameters():
        if "visual" in name:
            param.requires_grad = False
        elif "transformer.resblocks.11" in name or "ln_final" in name or "text_projection" in name:
            param.requires_grad = True
        else:
            param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr, weight_decay=0.01
    )

    # Create batched training loop
    n_images = len(dataset)
    n_pairs = len(prompt_pairs)

    model.train()
    history = []

    for epoch in range(epochs):
        epoch_losses = {"total": [], "clip": [], "consistency": []}

        # Shuffle image indices
        img_indices = np.random.permutation(n_images)

        for start in tqdm(range(0, n_images, batch_size),
                          desc=f"Epoch {epoch+1}/{epochs}"):
            batch_idx = img_indices[start:start + batch_size]
            actual_bs = len(batch_idx)

            # Get images
            images = torch.stack([dataset[i][0] for i in batch_idx]).to(device)

            # Get original captions for CLIP loss
            captions = [dataset[i][1][0] for i in batch_idx]
            caption_tokens = clip.tokenize(captions, truncate=True).to(device)

            # Sample random prompt pairs for consistency loss
            pair_indices = np.random.choice(n_pairs, size=actual_bs, replace=True)
            neutral_texts = [prompt_pairs[pi]["neutral"] for pi in pair_indices]
            attribute_texts = [prompt_pairs[pi]["attribute"] for pi in pair_indices]

            neutral_tokens = clip.tokenize(neutral_texts, truncate=True).to(device)
            attribute_tokens = clip.tokenize(attribute_texts, truncate=True).to(device)

            # Forward pass
            image_features = model.encode_image(images)
            caption_features = model.encode_text(caption_tokens)
            neutral_features = model.encode_text(neutral_tokens)
            attribute_features = model.encode_text(attribute_tokens)

            # Normalize
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            caption_features = caption_features / caption_features.norm(dim=-1, keepdim=True)
            neutral_features = neutral_features / neutral_features.norm(dim=-1, keepdim=True)
            attribute_features = attribute_features / attribute_features.norm(dim=-1, keepdim=True)

            # CLIP loss (image-caption alignment)
            logit_scale = model.logit_scale.exp()
            logits_per_image = logit_scale * image_features @ caption_features.t()
            logits_per_text = logits_per_image.t()
            l_clip = clip_loss(logits_per_image, logits_per_text)

            # Consistency loss (combined image-level + text-level)
            l_cons = combined_consistency_loss(image_features, neutral_features,
                                               attribute_features, delta=delta)

            # Total loss
            loss = l_clip + lam * l_cons

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Clamp logit scale
            with torch.no_grad():
                model.logit_scale.clamp_(0, np.log(100))

            epoch_losses["total"].append(loss.item())
            epoch_losses["clip"].append(l_clip.item())
            epoch_losses["consistency"].append(l_cons.item())

        avg_losses = {k: np.mean(v) for k, v in epoch_losses.items()}
        history.append(avg_losses)
        print(f"  Epoch {epoch+1}: total={avg_losses['total']:.4f}, "
              f"clip={avg_losses['clip']:.4f}, consistency={avg_losses['consistency']:.4f}")

    # Save model
    if save_path:
        torch.save(model.state_dict(), save_path)
        print(f"Model saved to {save_path}")

    return model, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="ViT-B/32")
    parser.add_argument("--max-images", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--lam", type=float, default=0.5, help="Lambda for consistency loss")
    parser.add_argument("--delta", type=float, default=0.05, help="Tolerance for consistency loss")
    parser.add_argument("--tag", default="finetuned")
    args = parser.parse_args()

    results_dir = Path(__file__).parent.parent / "results"
    results_dir.mkdir(exist_ok=True)

    # Setup data
    print("Setting up COCO val2017...")
    images_dir, ann_file = setup_coco_val()

    # Load model
    print(f"Loading CLIP {args.model}...")
    model, preprocess = clip.load(args.model, device=DEVICE)
    device = DEVICE

    # Create dataset
    dataset = COCORetrievalDataset(images_dir, ann_file, transform=preprocess,
                                    max_images=args.max_images)

    # Generate prompt pairs for training
    prompt_pairs = []
    prompt_pairs.extend(generate_prompt_pairs(OCCUPATIONS, "gender"))
    prompt_pairs.extend(generate_prompt_pairs(OCCUPATIONS, "race"))
    prompt_pairs.extend(generate_prompt_pairs(ACTIVITY_TEMPLATES, "gender"))
    prompt_pairs.extend(generate_prompt_pairs(ACTIVITY_TEMPLATES, "race"))

    print(f"Training with {len(prompt_pairs)} prompt pairs")

    save_path = str(results_dir / f"clip_{args.tag}_lam{args.lam}_delta{args.delta}.pt")

    model, history = finetune(
        model, preprocess, dataset, device, prompt_pairs,
        epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, lam=args.lam, delta=args.delta,
        save_path=save_path,
    )

    # Save training history
    history_path = str(results_dir / f"history_{args.tag}_lam{args.lam}_delta{args.delta}.json")
    with open(history_path, "w") as f:
        json.dump({
            "config": vars(args),
            "history": history,
        }, f, indent=2)
    print(f"History saved to {history_path}")


if __name__ == "__main__":
    main()
