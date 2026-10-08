# STEP 10: Gradients & Backpropagation (guide section 10)

import torch

from step06_dataloader import make_loaders
from step08_model import FlowerModel
from step09_loss import loss_function

# Tiny example: one weight. We want w * 3 to equal 10 (perfect w = 3.33)
w = torch.tensor(2.0, requires_grad=True)
loss = (w * 3 - 10) ** 2
loss.backward()
print("w:", w.item(), "| loss:", loss.item(), "| gradient:", w.grad.item())

lr = 0.01
new_w = w - lr * w.grad                         # the update rule
print("new w:", new_w.item(), "| new loss:", ((new_w * 3 - 10) ** 2).item())

# Our model: one batch
model = FlowerModel()
first_layer = model.layers[1]                   # Linear(12288, 128)
train_loader, _, _ = make_loaders()
X, y = next(iter(train_loader))

print("\ngradient before backward():", first_layer.weight.grad)
weight_before = first_layer.weight[0, :3].tolist()

loss = loss_function(model(X), y)
loss.backward()

print("weight shape:  ", first_layer.weight.shape)
print("gradient shape:", first_layer.weight.grad.shape)
print("first 3 gradients:", first_layer.weight.grad[0, :3].tolist())
print("weights changed by backward()?", weight_before != first_layer.weight[0, :3].tolist())
