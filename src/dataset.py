"""
Dataset loading utilities for MSCOCO val2017.
Downloads MSCOCO val2017 images and annotations if not present.
"""

import os
import json
import urllib.request
import zipfile
from pathlib import Path

import torch
from torch.utils.data import Dataset
from PIL import Image

DATA_DIR = Path(__file__).parent.parent / "data"

COCO_VAL_IMAGES_URL = "http://images.cocodataset.org/zips/val2017.zip"
COCO_VAL_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"


def download_file(url, dest_path):
    """Download a file with progress."""
    if dest_path.exists():
        print(f"  Already exists: {dest_path.name}")
        return
    print(f"  Downloading {url} ...")
    urllib.request.urlretrieve(url, str(dest_path))
    print(f"  Done: {dest_path.name}")


def setup_coco_val(data_dir=None):
    """Download and extract MSCOCO val2017 if needed."""
    if data_dir is None:
        data_dir = DATA_DIR
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    images_dir = data_dir / "val2017"
    ann_file = data_dir / "annotations" / "captions_val2017.json"

    if not images_dir.exists():
        zip_path = data_dir / "val2017.zip"
        download_file(COCO_VAL_IMAGES_URL, zip_path)
        print("  Extracting images...")
        with zipfile.ZipFile(str(zip_path), 'r') as z:
            z.extractall(str(data_dir))
        zip_path.unlink()

    if not ann_file.exists():
        zip_path = data_dir / "annotations_trainval2017.zip"
        download_file(COCO_VAL_ANN_URL, zip_path)
        print("  Extracting annotations...")
        with zipfile.ZipFile(str(zip_path), 'r') as z:
            z.extractall(str(data_dir))
        zip_path.unlink()

    return images_dir, ann_file


class COCORetrievalDataset(Dataset):
    """MSCOCO val2017 dataset for image-text retrieval evaluation."""

    def __init__(self, images_dir, ann_file, transform=None, max_images=1000):
        self.images_dir = Path(images_dir)
        self.transform = transform

        with open(ann_file) as f:
            coco = json.load(f)

        # Build image_id -> filename mapping
        id_to_file = {img["id"]: img["file_name"] for img in coco["images"]}

        # Build image_id -> captions mapping
        id_to_caps = {}
        for ann in coco["annotations"]:
            img_id = ann["image_id"]
            if img_id not in id_to_caps:
                id_to_caps[img_id] = []
            id_to_caps[img_id].append(ann["caption"])

        # Keep only images that exist and have captions
        self.samples = []
        for img_id, fname in id_to_file.items():
            if img_id in id_to_caps and (self.images_dir / fname).exists():
                self.samples.append({
                    "image_id": img_id,
                    "file_name": fname,
                    "captions": id_to_caps[img_id],
                })
            if max_images and len(self.samples) >= max_images:
                break

        print(f"Loaded {len(self.samples)} images from COCO val2017")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        img_path = self.images_dir / sample["file_name"]
        image = Image.open(str(img_path)).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, sample["captions"], sample["image_id"]
