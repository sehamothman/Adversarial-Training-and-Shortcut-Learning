"""Experiment 2: a digit on a coloured background, the "cow on grass" problem in miniature.

In training, each digit appears on "its" background colour 95% of the time. At test time the
background is changed. Example: python run_shortcuts.py --seed 0
"""
import argparse
import json
from pathlib import Path

import torch

from src import attacks as A
from src.data import choose_backgrounds, load, paint
from src.models import SmallCNN
from src.training import train_shortcut

EPS = 8 / 255    # limit of the attack, both for training on attacked data and for testing


@torch.no_grad()
def predict(model, x):
    return torch.cat([model(b).argmax(1) for b in x.split(1000)])


def percent(t):
    return t.float().mean().item() * 100


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--train-size", type=int, default=20000)
    p.add_argument("--match-rate", type=float, default=0.95)
    p.add_argument("--strengths", type=float, nargs="+", default=[0.1, 0.3, 0.5, 1.0])
    p.add_argument("--only", help="run only the methods whose name starts with this text")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("results/raw"))
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    g = torch.Generator().manual_seed(a.seed)
    x, y, xt, yt = load("mnist")
    n, order = a.train_size, torch.randperm(len(x), generator=g)
    lab, extra, val = order[:n], order[n:2 * n], order[-5000:]

    def scene(images, digits, rate):
        s = choose_backgrounds(digits, rate, g)
        return paint(images, s, g), s

    x_lab, s_lab = scene(x[lab], y[lab], a.match_rate)   # labelled, biased backgrounds
    x_ext, s_ext = scene(x[extra], y[extra], 0.1)        # backgrounds vary freely, digit labels unused
    x_val, _ = scene(x[val], y[val], 0.1)                # used only to choose the opponent strength
    x_same, _ = scene(xt, yt, 1.0)                       # test: usual background
    x_new, s_new = scene(xt, yt, 0.0)                    # test: always a different background
    s_empty = torch.arange(10).repeat(100)
    x_empty = paint(torch.zeros(1000, 1, 28, 28), s_empty, g)  # test: background with no digit

    def attack(model, u, v):
        return A.pgd_linf(model, u, v, EPS, 7, EPS / 4)

    runs = {"standard": {}, "attacked data": {"attack": attack}}
    for strength in a.strengths:
        runs[f"opponent, varied backgrounds, {strength}"] = dict(
            strength=strength, opponent_data=(x_ext, s_ext))
    for strength in a.strengths:
        runs[f"opponent, biased backgrounds, {strength}"] = dict(
            strength=strength, opponent_data=(x_lab, s_lab))

    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"shortcuts_seed{a.seed}.json"
    rows = json.loads(path.read_text())["results"] if a.only else {}
    for name, options in runs.items():
        if a.only and not name.startswith(a.only):
            continue
        torch.manual_seed(a.seed)
        model = SmallCNN(channels=3)
        guess = train_shortcut(model, x_lab, y[lab], a.epochs, **options)
        model.eval()
        new = predict(model, x_new)
        attacked = torch.cat([A.pgd_linf(model, u, v, EPS, 20, EPS / 8)
                              for u, v in zip(x_same.split(500), yt.split(500))])
        rows[name] = {
            "validation": percent(predict(model, x_val) == y[val]),
            "usual_background": percent(predict(model, x_same) == yt),
            "changed_background": percent(new == yt),
            "changed_follows_background": percent(new == s_new),
            "empty_follows_background": percent(predict(model, x_empty) == s_empty),
            "usual_background_pgd": percent(predict(model, attacked) == yt),
            "opponent_accuracy": guess * 100 if guess is not None else None,
        }
        print(a.seed, name, {k: v and round(v, 1) for k, v in rows[name].items()}, flush=True)

    args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k != "only"}
    path.write_text(json.dumps({"args": args, "results": rows}, indent=1))


if __name__ == "__main__":
    main()
