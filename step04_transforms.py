# STEP 4: Transforms & Data Augmentation (guide section 4)

import sys

import torch
from torchvision import transforms

from step01_raw_data import load_paths_and_labels
from step02_dataset import FlowerDataset

IMAGE_SIZE = 64     # the guide uses 224; 64 keeps training fast on a CPU
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# Validation / test: same processing every time
eval_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])

# Training: the same + random changes (augmentation)
train_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


if __name__ == "__main__":
    paths, labels = load_paths_and_labels()
    dataset = FlowerDataset(paths, labels, transform=eval_transform)

    image, label = dataset[42]
    print("shape:", image.shape)            # [channels, height, width]
    print("dtype:", image.dtype)
    print("min / max:", image.min().item(), image.max().item())
    print("label:", label)

    # python step04_transforms.py --show  ->  original vs what the model sees
    if "--show" in sys.argv:
        import matplotlib.pyplot as plt
        from PIL import Image

        def to_picture(tensor):          # undo Normalize so the colours look normal again
            return (tensor * torch.tensor(STD)[:, None, None] + torch.tensor(MEAN)[:, None, None]).permute(1, 2, 0).clamp(0, 1)

        original = Image.open(paths[42])
        pictures = [original, to_picture(eval_transform(original))]
        pictures += [to_picture(train_transform(original)) for _ in range(4)]
        titles = ["original", "eval (val/test)"] + ["train (random)"] * 4

        fig, axes = plt.subplots(1, 6, figsize=(15, 3))
        for ax, picture, title in zip(axes, pictures, titles):
            ax.imshow(picture)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        plt.show()
