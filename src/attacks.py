"""Attacks. Every attack keeps pixels in [0, 1] and works on a model in eval mode."""
import torch
import torch.nn.functional as F


def _grad(model, x, y):
    x = x.detach().requires_grad_(True)
    return torch.autograd.grad(F.cross_entropy(model(x), y, reduction="sum"), x)[0]


def fgsm(model, x, y, eps):
    """One signed gradient step of size eps."""
    return (x + eps * _grad(model, x, y).sign()).clamp(0, 1).detach()


def pgd_linf(model, x, y, eps, steps, step_size, random_start=True):
    """Repeated signed gradient steps, kept within eps of the original for every pixel."""
    adv = x + torch.empty_like(x).uniform_(-eps, eps) if random_start else x.clone()
    adv = adv.clamp(0, 1)
    for _ in range(steps):
        adv = adv + step_size * _grad(model, adv, y).sign()
        adv = torch.min(torch.max(adv, x - eps), x + eps).clamp(0, 1).detach()
    return adv


def pgd_l2(model, x, y, eps, steps, step_size):
    """Repeated gradient steps, kept within Euclidean distance eps of the original."""
    def norm(t):
        return t.flatten(1).norm(dim=1).clamp_min(1e-12)[:, None, None, None]
    delta = torch.randn_like(x)
    adv = (x + eps * torch.rand(len(x), 1, 1, 1) * delta / norm(delta)).clamp(0, 1)
    for _ in range(steps):
        g = _grad(model, adv, y)
        delta = adv + step_size * g / norm(g) - x
        delta = delta * (eps / norm(delta)).clamp(max=1)
        adv = (x + delta).clamp(0, 1).detach()
    return adv


def rotate_shift(x, degrees, dx, dy):
    """Rotate by degrees and shift by (dx, dy) pixels."""
    a = torch.tensor(degrees * torch.pi / 180)
    theta = torch.tensor([[torch.cos(a), -torch.sin(a), 2 * dx / x.shape[-1]],
                          [torch.sin(a), torch.cos(a), 2 * dy / x.shape[-2]]])
    grid = F.affine_grid(theta.expand(len(x), 2, 3), x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False)


@torch.no_grad()
def correct(model, x, y):
    return model(x).argmax(1) == y


def survives_rotation_shift(model, x, y, angles=(-30, -20, -10, 0, 10, 20, 30), shifts=(-3, 0, 3)):
    """True where the model is right for every rotation and shift tried. Uses no gradients."""
    ok = torch.ones(len(x), dtype=torch.bool)
    for angle in angles:
        for dx in shifts:
            for dy in shifts:
                ok &= correct(model, rotate_shift(x, angle, dx, dy), y)
    return ok


def survives_pgd(model, x, y, eps, steps, step_size, restarts):
    """True where the model is right after every random restart of PGD."""
    ok = correct(model, x, y)
    for _ in range(restarts):
        ok &= correct(model, pgd_linf(model, x, y, eps, steps, step_size), y)
    return ok
