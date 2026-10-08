# STEP 7: Device (CPU / GPU) (guide section 7)

import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


if __name__ == "__main__":
    print("device:", device)
    X = torch.ones(2, 3)
    print("before .to(device):", X.device)
    print("after  .to(device):", X.to(device).device)
