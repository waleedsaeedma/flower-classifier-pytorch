# STEP 9: Loss Functions (guide section 9)

from torch import nn

loss_function = nn.CrossEntropyLoss()


if __name__ == "__main__":
    import math

    import torch

    from step06_dataloader import make_loaders
    from step08_model import FlowerModel

    # Regression losses, the guide's example: prediction 8, target 10
    prediction, target = torch.tensor([8.0]), torch.tensor([10.0])
    print(
        "MSE:",
        nn.MSELoss()(prediction, target).item(),
        "| MAE:",
        nn.L1Loss()(prediction, target).item(),
    )

    # Cross-entropy on 3 classes, correct answer = class 2
    y = torch.tensor([2])
    print(
        "\nconfident & right:", loss_function(torch.tensor([[0.0, 0.0, 5.0]]), y).item()
    )
    print(
        "unsure:           ", loss_function(torch.tensor([[1.0, 1.0, 1.0]]), y).item()
    )
    print(
        "confident & wrong:", loss_function(torch.tensor([[5.0, 0.0, 0.0]]), y).item()
    )

    # Our untrained model on one real batch
    model = FlowerModel()
    train_loader, _, _ = make_loaders()
    X, y = next(iter(train_loader))
    loss = loss_function(model(X), y)
    print("\nuntrained model loss:", loss.item())
    print("pure guessing would give ln(102) =", math.log(102))
