# STEP 14: Monitor & Debug (guide section 14)
# Push ONE batch through the whole pipeline before training for hours.

import time

from step06_dataloader import make_loaders
from step07_device import device
from step08_model import NUM_CLASSES, FlowerModel
from step09_loss import loss_function
from step11_optimizer import make_optimizer

train_loader, _, _ = make_loaders()
model = FlowerModel().to(device)
optimizer = make_optimizer(model)

start = time.time()
X, y = next(iter(train_loader))                 # get one batch
load_time = time.time() - start

print("X:", X.shape, X.dtype, "        expect [32, 3, 64, 64] float32")
print("y:", y.shape, y.dtype, "                 expect [32] int64")
print("labels from", y.min().item(), "to", y.max().item(), f"         expect inside 0..{NUM_CLASSES - 1}")

start = time.time()
X, y = X.to(device), y.to(device)
outputs = model(X)
loss = loss_function(outputs, y)
loss.backward()
optimizer.step()
model_time = time.time() - start

print("outputs:", outputs.shape, f"           expect [32, {NUM_CLASSES}]")
print("loss:", round(loss.item(), 2), "                         expect about 4.6 (guessing)")
print(f"\nloading one batch: {load_time:.2f}s | model on one batch: {model_time:.3f}s")
