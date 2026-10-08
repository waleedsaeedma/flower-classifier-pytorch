# STEP 12: The Training Loop (guide section 12)

import time
from pathlib import Path

import torch

from step06_dataloader import make_loaders
from step07_device import device
from step08_model import FlowerModel
from step09_loss import loss_function
from step11_optimizer import make_optimizer

EPOCHS = 5
MODEL_FILE = Path(__file__).parent / "flower_model.pth"


def train_one_epoch(model, loader, optimizer):
    model.train()
    total_loss = 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)

        optimizer.zero_grad()                  # 1. clear old gradients
        outputs = model(X)                     # 2. forward pass -> logits
        loss = loss_function(outputs, y)       # 3. how wrong?
        loss.backward()                        # 4. compute gradients
        optimizer.step()                       # 5. update weights

        total_loss += loss.item()
    return total_loss / len(loader)            # average loss over the epoch


if __name__ == "__main__":
    train_loader, _, _ = make_loaders()
    model = FlowerModel().to(device)
    optimizer = make_optimizer(model)

    for epoch in range(1, EPOCHS + 1):
        start = time.time()
        loss = train_one_epoch(model, train_loader, optimizer)
        print(f"epoch {epoch}/{EPOCHS} | train loss {loss:.3f} | {time.time() - start:.0f}s")

    torch.save(model.state_dict(), MODEL_FILE)
    print("saved", MODEL_FILE.name)
