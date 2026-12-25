"""Fast checks of the parts the results depend on. Run with: python -m pytest tests"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import attacks as A
from src.data import choose_backgrounds, paint
from src.models import SmallCNN, reverse_gradient


def setup():
    torch.manual_seed(0)
    return SmallCNN().eval(), torch.rand(16, 1, 28, 28), torch.randint(0, 10, (16,))


def test_linf_attacks_stay_in_limits_and_raise_loss():
    model, x, y = setup()
    loss = torch.nn.functional.cross_entropy
    for adv in (A.fgsm(model, x, y, 0.1), A.pgd_linf(model, x, y, 0.1, 10, 0.025)):
        assert (adv - x).abs().max() <= 0.1 + 1e-6
        assert adv.min() >= 0 and adv.max() <= 1
        assert loss(model(adv), y) > loss(model(x), y)


def test_l2_attack_stays_in_limits():
    model, x, y = setup()
    adv = A.pgd_l2(model, x, y, 1.0, 10, 0.25)
    assert (adv - x).flatten(1).norm(dim=1).max() <= 1 + 1e-4
    assert adv.min() >= 0 and adv.max() <= 1


def test_zero_rotation_changes_nothing():
    _, x, _ = setup()
    assert torch.allclose(A.rotate_shift(x, 0, 0, 0), x, atol=1e-4)


def test_shift_moves_whole_pixels():
    _, x, _ = setup()
    assert torch.allclose(A.rotate_shift(x, 0, 3, 0)[..., :25], x[..., 3:], atol=1e-4)


def test_background_match_rate():
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, 10, (50000,), generator=g)
    assert (choose_backgrounds(y, 1.0, g) == y).all()
    assert (choose_backgrounds(y, 0.0, g) != y).all()
    assert abs((choose_backgrounds(y, 0.95, g) == y).float().mean() - 0.95) < 0.01


def test_paint_keeps_digit_white():
    g = torch.Generator().manual_seed(0)
    x = torch.zeros(1, 1, 28, 28)
    x[..., 10:12, 10:12] = 1
    out = paint(x, torch.tensor([3]), g)
    assert torch.allclose(out[..., 10:12, 10:12], torch.ones(1, 3, 2, 2))
    assert out[..., 0, 0].max() < 1


def test_reverse_gradient():
    x = torch.ones(3, requires_grad=True)
    reverse_gradient(x, 0.5).sum().backward()
    assert torch.allclose(x.grad, torch.full((3,), -0.5))
