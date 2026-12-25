# Adversarial training experiments

Two small experiments on two ways a machine learning model can fail:

1. **Attacks:** someone changes the input slightly to fool the model.
2. **Shortcuts:** the model learns the background instead of the object, like recognizing a cow by the grass.

The code accompanies the article *Adversarial Training in Machine Learning: Defending against new attacks and learning the right features*. It runs on an ordinary computer without a graphics card.

## Main results

Mean ± standard deviation over the repeated runs. Full tables are in [`results/`](results).

### Experiment 1: training on attacked data

Accuracy (%) over 3 runs.

| Test | MNIST: standard | FGSM | PGD | Fashion: standard | FGSM | PGD |
|---|---|---|---|---|---|---|
| No attack | 99.0 ± 0.0 | 89.4 ± 6.5 | 98.2 ± 0.1 | 90.3 ± 0.2 | 83.8 ± 0.3 | 83.4 ± 0.3 |
| FGSM attack | 2.7 ± 0.8 | 97.4 ± 2.7 | 90.8 ± 0.5 | 5.2 ± 2.8 | 72.8 ± 0.8 | 72.5 ± 0.8 |
| PGD attack | 0.0 ± 0.0 | 0.0 ± 0.0 | 84.7 ± 0.5 | 1.4 ± 1.1 | 66.1 ± 1.9 | 69.8 ± 1.1 |
| PGD copied from the standard model | 0.0 ± 0.0 | 27.4 ± 16.1 | 91.6 ± 0.1 | 1.4 ± 1.2 | 78.0 ± 1.3 | 78.5 ± 0.8 |
| Limit on total change (new) | 5.3 ± 1.0 | 11.8 ± 10.2 | 69.2 ± 4.3 | 13.2 ± 4.5 | 64.6 ± 1.3 | 65.2 ± 0.9 |
| Rotation and shift (new) | 0.0 ± 0.0 | 2.1 ± 3.6 | 0.0 ± 0.0 | 0.1 ± 0.1 | 1.3 ± 0.9 | 0.8 ± 0.5 |

- Training on a strong attack (PGD) protects well against that attack.
- On MNIST, training on a weak attack (FGSM) looks safe under FGSM but fails completely under PGD.
- No method protects against rotations and shifts, which were not used in training.

![Accuracy as the attack grows](figures/attack_strength.png)

### Experiment 2: shortcuts

Every digit has its own background color, which matches in 95% of the training images. Results (%) over 5 runs.

| Test | Standard | Attacked data | Opponent |
|---|---|---|---|
| Accuracy, usual background | 99.5 ± 0.1 | 99.9 ± 0.0 | 98.7 ± 0.4 |
| Accuracy, changed background | 71.6 ± 2.4 | 49.8 ± 3.9 | 83.3 ± 5.3 |
| Answer follows the changed background (lower is better) | 20.8 ± 2.4 | 44.0 ± 3.7 | 8.2 ± 4.2 |
| Empty background read as its digit (lower is better) | 74.2 ± 9.7 | 100.0 ± 0.0 | 69.1 ± 8.5 |
| Accuracy under a small PGD attack | 92.3 ± 0.6 | 99.3 ± 0.1 | 76.9 ± 4.5 |

- Standard training depends on the background.
- Training against an opponent reduces the shortcut but does not remove it.
- Training on attacked data makes the shortcut worse, while the opponent makes the model weaker against attacks.

![Example images](figures/shortcut_examples.png)
![Shortcut results](figures/shortcuts.png)

## How to run

Python 3.10 or newer is needed.

```bash
pip install -r requirements.txt
JOBS=4 bash run_all.sh
```

This downloads MNIST and Fashion-MNIST (about 42 MB), runs everything and rebuilds the tables and figures. Expect roughly 1.5 to 2 hours on 4 processor cores. To run one part:

```bash
python run_attacks.py --dataset mnist --seed 0      # experiment 1
python run_shortcuts.py --seed 0                    # experiment 2
python summarize.py                                 # tables and figures from results/raw
python -m pytest tests                              # quick checks (needs pytest)
```

The random seeds are fixed, but small differences between computers and PyTorch versions are normal. The reported results used Python 3.13 and PyTorch 2.16.

## Files

| Path | Content |
|---|---|
| `src/data.py` | Loads the images and paints the colored backgrounds |
| `src/attacks.py` | FGSM, PGD, rotation and shift attacks |
| `src/models.py` | The small network and the opponent |
| `src/training.py` | Standard training, training on attacked data, opponent training |
| `run_attacks.py`, `run_shortcuts.py` | The two experiments |
| `summarize.py`, `make_figures.py` | Tables and figures |
| `results/raw/` | Results of every single run |

## Settings that were changed during development

- **Experiment 1:** with full-size attacks from the first step, one MNIST model trained on PGD failed to learn. The attack now grows during the first 3 epochs, and all runs were repeated with this setting.
- **Experiment 2, opponent:** early versions with the Adam optimizer often made the shortcut worse. SGD with a decaying learning rate, as in Ganin et al., was stable. This was decided on validation images.
- **Experiment 2, attacked data:** the first limit, 0.1, made 2 of 5 models fail to learn. The limit was lowered to 8/255 for this method and all 5 runs were repeated. The remaining models trained with 0.1 depended on the background even more.
- **Opponent strength:** chosen by mean validation accuracy over the 5 runs. All strengths are reported in `results/shortcuts.csv`, including the ones that failed.

## Limits

The networks and images are small, and there are few repeated runs. The shortcut was built by hand, and the opponent was told what the shortcut is. It also saw 20,000 extra images with varied backgrounds, without using their digit labels. The variant without extra images is reported as "biased backgrounds" in `results/shortcuts.csv`.

## References

- I. J. Goodfellow, J. Shlens, C. Szegedy, "Explaining and harnessing adversarial examples," ICLR 2015. [arXiv:1412.6572](https://arxiv.org/abs/1412.6572)
- A. Madry et al., "Towards deep learning models resistant to adversarial attacks," ICLR 2018. [arXiv:1706.06083](https://arxiv.org/abs/1706.06083)
- Y. Ganin et al., "Domain-adversarial training of neural networks," JMLR 2016. [arXiv:1505.07818](https://arxiv.org/abs/1505.07818)
