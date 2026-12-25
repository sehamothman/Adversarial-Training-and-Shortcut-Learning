"""Experiment 1: does training on attacked data protect a model, and against which attacks?

Example: python run_attacks.py --dataset mnist --seed 0
"""
import argparse
import json
from pathlib import Path

import torch

from src import attacks as A
from src.data import load
from src.models import SmallCNN
from src.training import train

# eps: limit used in training and testing. l2: limit for the attack type not used in training.
SETTINGS = {
    "mnist": dict(eps=0.3, l2=2.0, sweep=[0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4]),
    "fashion": dict(eps=0.1, l2=1.0, sweep=[0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16]),
}
METHODS = ("standard", "fgsm", "pgd")


def mean_over_batches(fn, x, y, size=500):
    return torch.cat([fn(a, b).float() for a, b in zip(x.split(size), y.split(size))]).mean().item() * 100


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=SETTINGS, default="mnist")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--train-size", type=int, default=60000)
    p.add_argument("--attack-size", type=int, default=3000, help="test images used for the attacks")
    p.add_argument("--sweep-size", type=int, default=1000, help="test images used for each limit in the sweep")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("results/raw"))
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    x, y, xt, yt = load(a.dataset)
    x, y = x[:a.train_size], y[:a.train_size]
    xa, ya = xt[:a.attack_size], yt[:a.attack_size]
    cfg = SETTINGS[a.dataset]
    eps, step = cfg["eps"], cfg["eps"] / 4

    rows, source = {}, None
    for method in METHODS:
        torch.manual_seed(a.seed)
        model = SmallCNN()
        seconds = train(model, x, y, a.epochs, method, eps, steps=7, step_size=step)
        model.eval()
        source = source or model  # the standard model is trained first and is the source for transfer
        fine = eps / 10
        r = {
            "train_cpu_seconds": seconds,
            "clean": mean_over_batches(lambda u, v: A.correct(model, u, v), xt, yt),
            "fgsm": mean_over_batches(lambda u, v: A.correct(model, A.fgsm(model, u, v, eps), v), xa, ya),
            "pgd": mean_over_batches(lambda u, v: A.survives_pgd(model, u, v, eps, 40, fine, 3), xa, ya),
            "transfer": mean_over_batches(
                lambda u, v: A.correct(model, A.pgd_linf(source, u, v, eps, 40, fine), v), xa, ya),
            "l2": mean_over_batches(
                lambda u, v: A.correct(model, A.pgd_l2(model, u, v, cfg["l2"], 40, cfg["l2"] / 10), v), xa, ya),
            "rotation_shift": mean_over_batches(
                lambda u, v: A.survives_rotation_shift(model, u, v), xa, ya),
            "sweep": {str(e): mean_over_batches(
                lambda u, v: A.survives_pgd(model, u, v, e, 40, e / 10, 1), xt[:a.sweep_size], yt[:a.sweep_size])
                for e in cfg["sweep"]},
        }
        rows[method] = r
        print(a.dataset, a.seed, method, {k: round(v, 1) for k, v in r.items() if k != "sweep"}, flush=True)

    a.out.mkdir(parents=True, exist_ok=True)
    args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    (a.out / f"attacks_{a.dataset}_seed{a.seed}.json").write_text(
        json.dumps({"args": args, "settings": cfg, "results": rows}, indent=1))


if __name__ == "__main__":
    main()
