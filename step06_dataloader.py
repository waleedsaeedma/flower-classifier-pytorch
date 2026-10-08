# STEP 6: DataLoader, Batches & Epochs (guide section 6)

from torch.utils.data import DataLoader

from step05_split import make_splits

BATCH_SIZE = 32


def make_loaders():
    train_ds, val_ds, test_ds = make_splits()
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = make_loaders()
    print("batches per epoch -> train:", len(train_loader), "| val:", len(val_loader), "| test:", len(test_loader))

    X, y = next(iter(train_loader))        # one batch
    print("X:", X.shape)
    print("y:", y.shape)
    print("labels in this batch:", y.tolist())
