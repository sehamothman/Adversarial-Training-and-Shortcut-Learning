"""Datasets: MNIST, Fashion-MNIST, and digits on biased coloured backgrounds."""
import gzip
import urllib.request
from pathlib import Path

import numpy as np
import torch

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
BASE = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/"
FASHION_FILES = {
    "x_train": "train-images-idx3-ubyte.gz",
    "y_train": "train-labels-idx1-ubyte.gz",
    "x_test": "t10k-images-idx3-ubyte.gz",
    "y_test": "t10k-labels-idx1-ubyte.gz",
}

# One background colour (RGB) for each digit class.
PALETTE = torch.tensor([
    [0.80, 0.10, 0.10], [0.10, 0.60, 0.10], [0.10, 0.20, 0.80], [0.75, 0.70, 0.05],
    [0.60, 0.10, 0.70], [0.05, 0.65, 0.70], [0.85, 0.45, 0.05], [0.45, 0.30, 0.15],
    [0.80, 0.40, 0.60], [0.40, 0.40, 0.40],
])


def _download(name):
    path = DATA_DIR / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(BASE + path.name, tmp)
        tmp.rename(path)
    return path


def load(name):
    """Return (x_train, y_train, x_test, y_test); images are floats in [0, 1], shape N x 1 x 28 x 28."""
    if name == "mnist":
        with np.load(_download("mnist.npz")) as f:
            arrays = [f[k] for k in ("x_train", "y_train", "x_test", "y_test")]
    elif name == "fashion":
        arrays = []
        for key, filename in FASHION_FILES.items():
            with gzip.open(_download("fashion/" + filename)) as f:
                raw = f.read()
            if key.startswith("x"):
                arrays.append(np.frombuffer(raw, np.uint8, offset=16).reshape(-1, 28, 28))
            else:
                arrays.append(np.frombuffer(raw, np.uint8, offset=8))
    else:
        raise ValueError(f"unknown dataset: {name}")
    out = []
    for a in arrays:
        t = torch.from_numpy(a.copy())
        out.append(t.float().div(255).unsqueeze(1) if t.dim() == 3 else t.long())
    return tuple(out)


def choose_backgrounds(y, match_rate, generator):
    """Background id equals the digit with probability match_rate, otherwise it is one of the other nine."""
    other = (y + torch.randint(1, 10, y.shape, generator=generator)) % 10
    keep = torch.rand(y.shape, generator=generator) < match_rate
    return torch.where(keep, y, other)


def paint(x, background, generator, noise=0.05):
    """Draw white digits on a slightly noisy coloured background. x: N x 1 x 28 x 28."""
    colour = PALETTE[background][:, :, None, None]
    texture = colour + noise * torch.randn(len(x), 3, 28, 28, generator=generator)
    return (x + (1 - x) * texture).clamp(0, 1)
