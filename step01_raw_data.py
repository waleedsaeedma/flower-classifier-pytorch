# STEP 1: Raw Data & Labels  (guide section 1)
# Read Oxford's label file and line up every photo path with its label.
#
# Run:  python step01_raw_data.py          (prints a tour of the raw data)
#       python step01_raw_data.py --show   (also shows 12 random photos with their labels)

import sys
from pathlib import Path

import scipy.io
from PIL import Image
from torchvision.datasets import Flowers102

DATA_DIR = Path(__file__).parent / "data" / "flowers102"
IMAGE_DIR = DATA_DIR / "jpg"

# The 102 flower names, in class order: CLASS_NAMES[0] is class 0, and so on
CLASS_NAMES = Flowers102.classes


def load_paths_and_labels():
    """Return two lists that line up: paths[i] is a photo, labels[i] is its class (0-101)."""
    # imagelabels.mat is a MATLAB file. Inside it, "labels" holds one number per photo:
    # labels[0] is the class of image_00001.jpg, labels[1] of image_00002.jpg, ...
    mat = scipy.io.loadmat(DATA_DIR / "imagelabels.mat")
    raw_labels = mat["labels"][0]                       # numbers 1..102 (MATLAB counts from 1)

    # PyTorch wants classes counted from 0, so shift every label down by one: 1..102 -> 0..101
    labels = [int(label) - 1 for label in raw_labels]

    # The photos are named image_00001.jpg, image_00002.jpg, ... (5 digits, counting from 1)
    paths = [IMAGE_DIR / f"image_{i:05d}.jpg" for i in range(1, len(labels) + 1)]
    return paths, labels


def show_examples(paths, labels, count=12):
    """Open a window with random photos, each titled with its label number and flower name."""
    import random

    import matplotlib.pyplot as plt

    picks = random.sample(range(len(paths)), count)
    fig, axes = plt.subplots(3, count // 3, figsize=(12, 9))
    for ax, i in zip(axes.flat, picks):
        ax.imshow(Image.open(paths[i]))
        ax.set_title(f"{paths[i].name}\ny = {labels[i]}: {CLASS_NAMES[labels[i]]}", fontsize=8)
        ax.axis("off")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    paths, labels = load_paths_and_labels()

    # label = the tag on ONE photo (8189 of them) · class = a flower TYPE (102 of them)
    print("NUMBER OF PHOTOS:", len(paths))
    print("NUMBER OF LABELS (one tag per photo):", len(labels))
    print("NUMBER OF CLASSES (different flower types):", len(set(labels)),
          "| class numbers go from", min(labels), "to", max(labels))

    print("\nFIRST 5 SAMPLES  (X = photo path, y = label number -> flower name):")
    for path, label in zip(paths[:5], labels[:5]):
        print(f"  X = {path.name}   y = {label:3d}  ->  {CLASS_NAMES[label]}")

    # How many photos does each flower type have?
    counts = [labels.count(c) for c in range(len(CLASS_NAMES))]
    fewest, most = counts.index(min(counts)), counts.index(max(counts))
    print(f"\nPHOTOS PER CLASS: between {min(counts)} and {max(counts)}")
    print(f"  fewest: {CLASS_NAMES[fewest]} ({min(counts)} photos)")
    print(f"  most:   {CLASS_NAMES[most]} ({max(counts)} photos)")

    found = sum(p.exists() for p in paths)
    print(f"\nPHOTOS FOUND ON DISK: {found} of {len(paths)}")

    # python step01_raw_data.py --show   -> also look at some photos with their labels
    if "--show" in sys.argv:
        show_examples(paths, labels)
