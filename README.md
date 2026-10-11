# Flower Classifier: from messy raw files to a trained PyTorch model

A simple, step-by-step example of turning **raw, messy image data** into something PyTorch can train on, then training and evaluating an image classifier.

Real-world data rarely arrives ready to use. Here, the [Oxford Flowers 102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) dataset comes as:

- 8,189 JPEGs with meaningless names (`image_00001.jpg` …) and **different sizes** (500–1168 px per side)
- labels in a separate **MATLAB file**, numbered **1–102** (PyTorch expects 0–101)
- labels stored **in order**, so all photos of one flower sit together
- **unbalanced** classes: between 40 and 258 photos per flower

Each step below handles one of these problems, or one part of training, in its own short file.

## The steps

| File | What it does |
|---|---|
| `step01_raw_data.py` | Reads the MATLAB label file, shifts labels 1–102 → 0–101, lines up each photo path with its label. `--show` displays photos with their labels. |
| `step02_dataset.py` | Custom `Dataset` class: stores paths only and loads each photo when it's requested (lazy loading). Converts every image to RGB. |
| `step03_validation.py` | Opens every photo and skips missing, empty, corrupted, cut-off or tiny files, keeping paths and labels aligned. |
| `step04_transforms.py` | Resize + crop to one size, to tensor, normalize. Random flip/rotation/colour for training only. `--show` displays what the model sees. |
| `step05_split.py` | 80 / 10 / 10 train / validation / test split with a fixed seed. Training gets augmentation, validation/test don't. |
| `step06_dataloader.py` | Batches of 32, shuffled for training. |
| `step07_device.py` | Uses the GPU if available, otherwise the CPU. |
| `step08_model.py` | `Flatten → Linear → ReLU → Linear` → 102 logits. |
| `step09_loss.py` | `CrossEntropyLoss`, with examples of how it scores right, unsure and wrong guesses. |
| `step10_gradients.py` | What `loss.backward()` computes, and that it doesn't change the weights. |
| `step11_optimizer.py` | Adam, `zero_grad()` and `step()`. |
| `step12_training.py` | The training loop. Trains for 5 epochs and saves `flower_model.pth`. |
| `step13_evaluate.py` | Accuracy on the validation set. |
| `step14_debug.py` | Pushes one batch through the whole pipeline and checks every shape before you train for real. |

Each file can be run on its own (`python step05_split.py`), and later steps import from earlier ones.

## Results

The model trains on 64×64 images on a CPU, 5 epochs, about 2.5 minutes per epoch.

| | |
|---|---|
| Random guessing (1 of 102) | 1.0% |
| **Validation accuracy** | **20.7%** |
| Train loss / validation loss | 3.16 / 4.12 |

That's about 20× better than guessing. The gap between train and validation loss shows the simple model is starting to overfit. A convolutional network (CNN) would do much better. This project focuses on the data pipeline, not the model.

## Run it

**In the browser:** [![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/waleedsaeedma/flower-classifier-pytorch) sets up Python, the libraries and Docker automatically. Then download the data (below).

**On your computer:** requires Python 3 with `torch`, `torchvision`, `scipy`, `pillow` and `matplotlib`.

```
pip install torch torchvision scipy pillow matplotlib
```

Download the data (~330 MB) into `data/flowers102/`:

```
mkdir -p data/flowers102 && cd data/flowers102
curl -LO https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz
curl -LO https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat
tar -xzf 102flowers.tgz && cd ../..
```

Then run the steps in order, for example:

```
python step01_raw_data.py --show
python step14_debug.py
python step12_training.py
python step13_evaluate.py
```
