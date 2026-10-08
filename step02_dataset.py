# STEP 2: Custom Dataset (guide section 2)
# Where is my data, how many samples do I have, and how do I retrieve one sample?

from PIL import Image
from torch.utils.data import Dataset

from step01_raw_data import CLASS_NAMES, load_paths_and_labels


class FlowerDataset(Dataset):

    def __init__(self, data, labels, transform=None):
        self.data = data            # file paths (lazy loading)
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        image = Image.open(self.data[index]).convert("RGB")
        label = self.labels[index]

        if self.transform:
            image = self.transform(image)

        return image, label


if __name__ == "__main__":
    paths, labels = load_paths_and_labels()
    dataset = FlowerDataset(paths, labels)

    image, label = dataset[42]
    print("len(dataset):", len(dataset))
    print("dataset[42]:", image.size, label, CLASS_NAMES[label])
