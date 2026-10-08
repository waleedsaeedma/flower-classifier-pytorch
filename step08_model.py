# STEP 8: The Model (guide section 8)

from torch import nn

from step01_raw_data import CLASS_NAMES
from step04_transforms import IMAGE_SIZE

NUM_CLASSES = len(CLASS_NAMES)      # 102


class FlowerModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * IMAGE_SIZE * IMAGE_SIZE, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x):
        return self.layers(x)


if __name__ == "__main__":
    from step06_dataloader import make_loaders
    from step07_device import device

    model = FlowerModel().to(device)
    print(model)
    print("parameters:", sum(p.numel() for p in model.parameters()))

    train_loader, _, _ = make_loaders()
    X, y = next(iter(train_loader))
    outputs = model(X.to(device))

    print("\nX:", X.shape, "-> outputs:", outputs.shape)
    print("logits of photo 0 (first 5 of 102):", outputs[0, :5].tolist())
    print("predicted:", outputs.argmax(dim=1)[:8].tolist())
    print("correct:  ", y[:8].tolist())
