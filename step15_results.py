# STEP 15: Results Report  (precision, recall, F1, confusion matrix, pictures)
# Accuracy alone hides a lot with 102 unbalanced classes. This step scores the trained model
# on the TEST set (photos it has never seen, not even for choosing settings) and writes
# everything into the results/ folder:
#
#   results/RESULTS.md              the report (numbers + pictures + what they mean)
#   results/metrics.json            every overall number, for other scripts
#   results/per_class_metrics.csv   precision / recall / F1 / support for each of the 102 flowers
#   results/*.png                   the pictures
#
# Run:  python step12_training.py   (trains and saves flower_model.pth + results/history.json)
#       python step15_results.py

import csv
import json
import random
from pathlib import Path

import matplotlib
import torch
from PIL import Image

matplotlib.use("Agg")                   # draw straight into PNG files, no window needed
import matplotlib.pyplot as plt         # noqa: E402

from step01_raw_data import CLASS_NAMES                       # noqa: E402
from step06_dataloader import make_loaders                    # noqa: E402
from step07_device import device                              # noqa: E402
from step08_model import NUM_CLASSES, FlowerModel             # noqa: E402
from step09_loss import loss_function                         # noqa: E402
from step12_training import HISTORY_FILE, MODEL_FILE          # noqa: E402

RESULTS_DIR = Path(__file__).parent / "results"


# ---------- 1. Predictions ----------

def collect_predictions(model, loader):
    """Run the model over a whole loader. Returns (logits [N, 102], true labels [N])."""
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for X, y in loader:
            all_logits.append(model(X.to(device)).cpu())
            all_labels.append(y)
    return torch.cat(all_logits), torch.cat(all_labels)


# ---------- 2. Metrics ----------

def confusion_matrix(labels, predictions, num_classes=NUM_CLASSES):
    """cm[true, predicted] = how many photos of flower `true` the model called `predicted`."""
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    cm.index_put_((labels, predictions), torch.ones_like(labels), accumulate=True)
    return cm


def safe_divide(a, b):
    """a / b, but 0 where b is 0 (e.g. precision of a flower the model never predicted)."""
    return torch.where(b > 0, a / torch.where(b > 0, b, torch.ones_like(b)), torch.zeros_like(a))


def per_class_scores(cm):
    tp = cm.diag().float()                  # right answers for each flower
    predicted = cm.sum(dim=0).float()       # how often the model SAID this flower (column sums)
    support = cm.sum(dim=1).float()         # how many test photos really ARE this flower (row sums)

    precision = safe_divide(tp, predicted)  # when it says "rose", how often is it a rose?
    recall = safe_divide(tp, support)       # of all real roses, how many did it find?
    f1 = safe_divide(2 * precision * recall, precision + recall)   # one number that needs both
    return precision, recall, f1, support


def summarize(logits, labels):
    predictions = logits.argmax(dim=1)
    cm = confusion_matrix(labels, predictions)
    precision, recall, f1, support = per_class_scores(cm)

    present = support > 0                   # flowers that have at least one test photo
    weights = support[present] / support.sum()
    top5 = logits.topk(5, dim=1).indices

    overall = {
        "test_photos": len(labels),
        "classes_in_test_set": int(present.sum()),
        "accuracy": (predictions == labels).float().mean().item(),
        "top5_accuracy": (top5 == labels[:, None]).any(dim=1).float().mean().item(),
        "loss": loss_function(logits, labels).item(),
        # macro = every flower counts the same, however many photos it has
        "macro_precision": precision[present].mean().item(),
        "macro_recall": recall[present].mean().item(),
        "macro_f1": f1[present].mean().item(),
        # weighted = flowers with more test photos count more
        "weighted_precision": (precision[present] * weights).sum().item(),
        "weighted_recall": (recall[present] * weights).sum().item(),
        "weighted_f1": (f1[present] * weights).sum().item(),
        "classes_never_predicted": int((cm.sum(dim=0) == 0).sum()),
        "classes_with_zero_recall": int(((recall == 0) & present).sum()),
        "random_guessing_accuracy": 1 / NUM_CLASSES,
    }
    per_class = [
        {"class": c, "name": CLASS_NAMES[c], "precision": precision[c].item(),
         "recall": recall[c].item(), "f1": f1[c].item(), "support": int(support[c])}
        for c in range(NUM_CLASSES)
    ]
    return overall, per_class, cm, predictions


def most_confused_pairs(cm, top=10):
    """The (true, predicted) mix-ups that happen most often, ignoring correct answers."""
    off_diagonal = cm.clone()
    off_diagonal.fill_diagonal_(0)
    counts, flat = off_diagonal.flatten().topk(top)
    return [(int(i) // NUM_CLASSES, int(i) % NUM_CLASSES, int(n)) for n, i in zip(counts, flat) if n > 0]


# ---------- 3. Pictures ----------

def plot_training_curves(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.plot(epochs, history["train_loss"], "o-", label="train loss")
    left.plot(epochs, history["val_loss"], "o-", label="validation loss")
    left.set(title="Loss per epoch (lower is better)", xlabel="epoch", ylabel="cross-entropy loss")
    left.legend()
    right.plot(epochs, [a * 100 for a in history["val_accuracy"]], "o-", color="tab:green",
               label="validation accuracy")
    right.axhline(100 / NUM_CLASSES, color="gray", linestyle="--", label="random guessing")
    right.set(title="Validation accuracy per epoch", xlabel="epoch", ylabel="accuracy (%)")
    right.legend()
    for ax in (left, right):
        ax.set_xticks(list(epochs))
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion_matrix(cm, path):
    # divide each row by its total, so every flower's row shows the SHARE of its photos
    rows = cm.float() / cm.sum(dim=1, keepdim=True).clamp(min=1)
    fig, ax = plt.subplots(figsize=(10, 9))
    image = ax.imshow(rows, cmap="Blues", vmin=0, vmax=1)
    ax.set(title="Confusion matrix on the test set (each row adds up to 1)",
           xlabel="predicted class", ylabel="true class")
    ticks = list(range(0, NUM_CLASSES, 10))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="share of that flower's photos")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_f1_overview(per_class, path, count=15):
    """Left: the best flowers. Right: how F1 is spread over ALL flowers (shows how many score 0)."""
    tested = [row for row in per_class if row["support"] > 0]
    best = sorted(tested, key=lambda row: (row["f1"], row["support"]))[-count:]
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 6))

    left.barh([f"{row['name']} (n={row['support']})" for row in best], [row["f1"] for row in best],
              color="tab:green")
    left.set(title=f"Best {count} flowers by F1", xlabel="F1 score", xlim=(0, 1))
    left.tick_params(axis="y", labelsize=8)
    left.grid(axis="x", alpha=0.3)

    zero = sum(row["f1"] == 0 for row in tested)
    right.hist([row["f1"] for row in tested], bins=[i / 10 for i in range(11)],
               color="tab:blue", edgecolor="white")
    right.set(title=f"F1 of all {len(tested)} flowers in the test set\n"
                    f"({zero} flowers score exactly 0: never recognised)",
              xlabel="F1 score", ylabel="number of flowers", xlim=(0, 1))
    right.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_precision_recall(per_class, path):
    tested = [row for row in per_class if row["support"] > 0]
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter([r["recall"] for r in tested], [r["precision"] for r in tested],
               s=[r["support"] * 12 for r in tested], alpha=0.5, edgecolor="black", linewidth=0.5)
    ax.set(title="Precision vs recall, one dot per flower\n(bigger dot = more test photos)",
           xlabel="recall (found the real ones)", ylabel="precision (was right when it said so)",
           xlim=(-0.05, 1.05), ylim=(-0.05, 1.05))
    at_zero = sum(r["recall"] == 0 and r["precision"] == 0 for r in tested)
    if at_zero:
        ax.annotate(f"{at_zero} flowers stacked here:\nnever recognised", xy=(0, 0), xytext=(0.55, 0.02),
                    arrowprops={"arrowstyle": "->"}, fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_sample_predictions(paths, labels, predictions, path, per_group=8):
    """8 photos it got right and 8 it got wrong, picked at random (fixed seed)."""
    rng = random.Random(0)
    right = [i for i in range(len(labels)) if predictions[i] == labels[i]]
    wrong = [i for i in range(len(labels)) if predictions[i] != labels[i]]
    picks = rng.sample(right, min(per_group, len(right))) + rng.sample(wrong, min(per_group, len(wrong)))

    fig, axes = plt.subplots(4, 4, figsize=(13, 14))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, picks):
        image = Image.open(paths[i]).convert("RGB")
        image.thumbnail((300, 300))
        ok = predictions[i] == labels[i]
        ax.imshow(image)
        ax.set_title(f"predicted: {CLASS_NAMES[predictions[i]]}\ntrue: {CLASS_NAMES[labels[i]]}",
                     fontsize=9, color="green" if ok else "red")
    fig.suptitle("Test photos: top two rows correct (green), bottom two rows wrong (red)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=100, pil_kwargs={"quality": 85})
    plt.close(fig)


# ---------- 4. Report ----------

def write_report(overall, per_class, pairs, history, path):
    pct = lambda x: f"{x:.1%}"     # noqa: E731
    tested = sorted((r for r in per_class if r["support"] > 0), key=lambda r: (-r["f1"], -r["support"]))

    lines = [
        "# Results",
        "",
        "Generated by `python step15_results.py` from the trained `flower_model.pth`.",
        f"All scores are on the **test set**: {overall['test_photos']} photos covering "
        f"{overall['classes_in_test_set']} of the {NUM_CLASSES} flowers. The model never saw these "
        "photos during training or validation.",
        "",
        "## Overall scores",
        "",
        "| Metric | Score | What it means |",
        "|---|---|---|",
        f"| Accuracy | **{pct(overall['accuracy'])}** | share of test photos with the right flower as the top guess |",
        f"| Top-5 accuracy | **{pct(overall['top5_accuracy'])}** | the right flower is somewhere in the model's 5 best guesses |",
        f"| Random guessing | {pct(overall['random_guessing_accuracy'])} | 1 in {NUM_CLASSES}, for comparison |",
        f"| Test loss | {overall['loss']:.3f} | cross-entropy; pure guessing gives ln(102) = 4.625 |",
        "",
        "| Average | Precision | Recall | F1 score |",
        "|---|---|---|---|",
        f"| Macro (every flower counts the same) | {pct(overall['macro_precision'])} | "
        f"{pct(overall['macro_recall'])} | **{pct(overall['macro_f1'])}** |",
        f"| Weighted (flowers with more photos count more) | {pct(overall['weighted_precision'])} | "
        f"{pct(overall['weighted_recall'])} | **{pct(overall['weighted_f1'])}** |",
        "",
        "- **Precision**: when the model says *rose*, how often is it really a rose?",
        "- **Recall**: of all the real roses, how many did the model find?",
        "- **F1 score**: the harmonic mean of precision and recall. It is only high when *both* are high.",
        "- **Macro / weighted**: each score is first worked out per flower, then averaged. That is why the "
        "average F1 can be lower than both the average precision and the average recall.",
        "",
        f"Of the {overall['classes_in_test_set']} flowers in the test set, the model never finds a single "
        f"photo of **{overall['classes_with_zero_recall']}** (recall 0%), and it never predicts "
        f"**{overall['classes_never_predicted']}** of the {NUM_CLASSES} flowers at all. When the weighted "
        "scores are higher than the macro scores, the model does better on the flowers that have many photos.",
        "",
    ]
    if history:
        lines += [
            "## Training curves",
            "",
            "![Training curves](training_curves.png)",
            "",
            "| Epoch | Train loss | Validation loss | Validation accuracy |",
            "|---|---|---|---|",
        ]
        lines += [f"| {e + 1} | {t:.3f} | {v:.3f} | {pct(a)} |" for e, (t, v, a) in enumerate(
            zip(history["train_loss"], history["val_loss"], history["val_accuracy"]))]
        lines += ["", "When train loss keeps falling but validation loss doesn't, the model is starting "
                  "to memorise the training photos (overfitting).", ""]
    lines += [
        "## Example predictions",
        "",
        "![Sample predictions](sample_predictions.jpg)",
        "",
        "## Confusion matrix",
        "",
        "Row = the real flower, column = what the model said. A perfect model would show only the "
        "diagonal line.",
        "",
        "![Confusion matrix](confusion_matrix.png)",
        "",
        "### Most common mix-ups",
        "",
        "| Real flower | Predicted as | Times |",
        "|---|---|---|",
    ]
    lines += [f"| {CLASS_NAMES[t]} | {CLASS_NAMES[p]} | {n} |" for t, p, n in pairs]
    lines += [
        "",
        "## Per-flower scores",
        "",
        "![Best flowers by F1, and F1 of all flowers](per_class_f1.png)",
        "",
        "![Precision vs recall per flower](precision_vs_recall.png)",
        "",
        "Every flower in the test set, best F1 first (`n` = test photos of that flower). "
        "The same table is in [`per_class_metrics.csv`](per_class_metrics.csv).",
        "",
        "| # | Flower | Precision | Recall | F1 | n |",
        "|---|---|---|---|---|---|",
    ]
    lines += [f"| {r['class']} | {r['name']} | {pct(r['precision'])} | {pct(r['recall'])} | "
              f"{pct(r['f1'])} | {r['support']} |" for r in tested]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    RESULTS_DIR.mkdir(exist_ok=True)

    model = FlowerModel().to(device)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=device))
    _, _, test_loader = make_loaders()
    test_ds = test_loader.dataset

    logits, labels = collect_predictions(model, test_loader)
    overall, per_class, cm, predictions = summarize(logits, labels)
    pairs = most_confused_pairs(cm)
    history = json.loads(HISTORY_FILE.read_text()) if HISTORY_FILE.exists() else None

    (RESULTS_DIR / "metrics.json").write_text(json.dumps(overall, indent=2))
    with open(RESULTS_DIR / "per_class_metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["class", "name", "precision", "recall", "f1", "support"])
        writer.writeheader()
        writer.writerows(per_class)

    if history:
        plot_training_curves(history, RESULTS_DIR / "training_curves.png")
    plot_confusion_matrix(cm, RESULTS_DIR / "confusion_matrix.png")
    plot_f1_overview(per_class, RESULTS_DIR / "per_class_f1.png")
    plot_precision_recall(per_class, RESULTS_DIR / "precision_vs_recall.png")
    plot_sample_predictions(test_ds.data, labels.tolist(), predictions.tolist(),
                            RESULTS_DIR / "sample_predictions.jpg")
    write_report(overall, per_class, pairs, history, RESULTS_DIR / "RESULTS.md")

    for key in ["accuracy", "top5_accuracy", "macro_precision", "macro_recall", "macro_f1",
                "weighted_precision", "weighted_recall", "weighted_f1"]:
        print(f"{key:20s} {overall[key]:.1%}")
    print("\nwrote", ", ".join(sorted(p.name for p in RESULTS_DIR.iterdir())))
