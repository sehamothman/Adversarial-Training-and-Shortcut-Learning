"""Training loops for the three methods."""
import math
import time

import torch
import torch.nn.functional as F

from .attacks import fgsm, pgd_linf
from .models import Opponent, reverse_gradient


def batches(n, size):
    return torch.randperm(n).split(size)


def train(model, x, y, epochs, method="standard", eps=0.0, steps=10, step_size=None,
          batch_size=128, lr=1e-3, warmup=3):
    """Standard training or training on attacked data. Returns the training time in seconds.

    The attack grows linearly to its full size over the first `warmup` epochs. Without this,
    the small network can collapse to a constant answer when it meets large attacks from the start.
    """
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(epochs * 0.8)], 0.1)
    ramp, step = warmup * -(-len(x) // batch_size), 0
    start = time.process_time()
    for _ in range(epochs):
        for idx in batches(len(x), batch_size):
            xb, yb = x[idx], y[idx]
            step += 1
            scale = min(1.0, step / ramp) if ramp else 1.0
            if method == "fgsm":
                xb = fgsm(model, xb, yb, eps * scale)
            elif method == "pgd":
                xb = pgd_linf(model, xb, yb, eps * scale, steps, step_size * scale)
            elif method != "standard":
                raise ValueError(method)
            loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
    return time.process_time() - start


def train_shortcut(model, x, y, epochs, strength=0.0, opponent_data=None, attack=None,
                   batch_size=128, lr=0.02):
    """Training for the shortcut experiment, with the same optimizer for every method.

    opponent_data: (images, background ids) shown to the opponent. The opponent learns to read the
        background from the features. The learner receives the reversed gradient, scaled by
        `strength`, so it removes whatever helps the opponent. Digit labels of these images are
        never used.
    attack: optional function (model, x, y) -> attacked x, for training on attacked data.
    Returns the opponent's mean accuracy over the last 50 steps, or None without an opponent.

    SGD with a decaying learning rate follows Ganin et al. (2016). With Adam the game was unstable.
    """
    opponent = Opponent()
    opt = torch.optim.SGD([*model.parameters(), *opponent.parameters()], lr=lr, momentum=0.9)
    total, step, guesses = epochs * -(-len(x) // batch_size), 0, []
    for _ in range(epochs):
        order = batches(len(x), batch_size)
        order_opp = batches(len(opponent_data[0]), batch_size) if opponent_data else order
        for idx, jdx in zip(order, order_opp):
            progress = step / total
            for group in opt.param_groups:
                group["lr"] = lr / (1 + 10 * progress) ** 0.75
            xb = attack(model, x[idx], y[idx]) if attack else x[idx]
            loss = F.cross_entropy(model(xb), y[idx])
            if opponent_data:
                ramp = 2 / (1 + math.exp(-10 * progress)) - 1
                s = opponent_data[1][jdx]
                f = model.features(opponent_data[0][jdx])
                guess = opponent(reverse_gradient(f, strength * ramp))
                loss = loss + F.cross_entropy(guess, s)
                guesses.append((guess.argmax(1) == s).float().mean().item())
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    return sum(guesses[-50:]) / 50 if guesses else None
