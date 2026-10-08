# STEP 11: Optimizer & zero_grad() (guide section 11)

import torch

LEARNING_RATE = 0.001


def make_optimizer(model):
    return torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)


if __name__ == "__main__":
    from step06_dataloader import make_loaders
    from step08_model import FlowerModel
    from step09_loss import loss_function

    model = FlowerModel()
    optimizer = make_optimizer(model)
    train_loader, _, _ = make_loaders()
    X, y = next(iter(train_loader))
    layer = model.layers[1]

    # Gradients ADD UP if you don't clear them
    loss_function(model(X), y).backward()
    once = layer.weight.grad[0, 0].item()
    loss_function(model(X), y).backward()
    print("gradient after 1 backward:", once)
    print("gradient after 2 backward:", layer.weight.grad[0, 0].item(), "(doubled)")
    optimizer.zero_grad()
    print("after zero_grad():", layer.weight.grad)

    # step() is what changes the weights
    before = layer.weight[0, 0].item()
    loss_function(model(X), y).backward()
    optimizer.step()
    print("\nweight before step():", before)
    print("weight after  step():", layer.weight[0, 0].item())

    # The 5 lines, repeated on the same batch: loss should fall
    print()
    for i in range(5):
        optimizer.zero_grad()
        loss = loss_function(model(X), y)
        loss.backward()
        optimizer.step()
        print(f"update {i + 1}: loss {loss.item():.3f}")
