# STEP 5: Train / Validation / Test Split (guide section 5)

import torch
from torch.utils.data import random_split

from step01_raw_data import load_paths_and_labels
from step02_dataset import FlowerDataset
from step04_transforms import eval_transform, train_transform


def make_splits():
    paths, labels = load_paths_and_labels()
    n = len(paths)
    sizes = [int(n * 0.8), int(n * 0.1)]
    sizes.append(n - sum(sizes))                        # 80% / 10% / the rest

    # split the photo NUMBERS; the seed gives the same split every run
    generator = torch.Generator().manual_seed(42)
    train_idx, val_idx, test_idx = random_split(range(n), sizes, generator=generator)

    def subset(indices, transform):
        return FlowerDataset([paths[i] for i in indices], [labels[i] for i in indices], transform)

    return (subset(train_idx, train_transform),         # augmentation
            subset(val_idx, eval_transform),            # no augmentation
            subset(test_idx, eval_transform))


if __name__ == "__main__":
    train_ds, val_ds, test_ds = make_splits()
    for name, ds in [("train", train_ds), ("val", val_ds), ("test", test_ds)]:
        print(f"{name:5s}: {len(ds)} photos, {len(set(ds.labels))} classes")
