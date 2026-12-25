"""Small convolutional network and the parts needed for opponent training."""
import torch
import torch.nn as nn


class SmallCNN(nn.Module):
    """Two convolution layers and one hidden layer. `features` is what the opponent sees."""

    def __init__(self, channels=1, width=100):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, 5, stride=2, padding=2), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 7 * 7, width), nn.ReLU(),
        )
        self.head = nn.Linear(width, 10)

    def features(self, x):
        return self.body(x)

    def forward(self, x):
        return self.head(self.body(x))


class Opponent(nn.Module):
    """Tries to guess the background from the learner's features."""

    def __init__(self, width=100):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(width, 100), nn.ReLU(), nn.Linear(100, 10))

    def forward(self, f):
        return self.net(f)


class _Reverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, strength):
        ctx.strength = strength
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.strength * grad, None


def reverse_gradient(x, strength):
    """Identity in the forward pass; flips and scales the gradient in the backward pass."""
    return _Reverse.apply(x, strength)
