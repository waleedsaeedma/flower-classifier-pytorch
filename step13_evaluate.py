# STEP 13: Validation, Test & Accuracy (guide section 13)

import torch

from step07_device import device
from step09_loss import loss_function


def evaluate(model, loader):
    model.eval()
    correct, total, total_loss = 0, 0, 0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            outputs = model(X)
            total_loss += loss_function(outputs, y).item()
            predictions = outputs.argmax(dim=1)
            correct += (predictions == y).sum().item()
            total += y.size(0)
    return correct / total, total_loss / len(loader)


if __name__ == "__main__":
    from step06_dataloader import make_loaders
    from step08_model import FlowerModel
    from step12_training import MODEL_FILE

    model = FlowerModel().to(device)
    model.load_state_dict(torch.load(MODEL_FILE))

    _, val_loader, _ = make_loaders()
    accuracy, loss = evaluate(model, val_loader)
    print(f"validation accuracy: {accuracy:.1%} | validation loss: {loss:.3f}")
    print("random guessing:     1.0%")
