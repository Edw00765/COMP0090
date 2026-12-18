# COMP0090 – Minibatch SGD noise

Can minibatch noise disappear at a minimum even when labels conflict? We tested this with small examples and real votes from CIFAR-10H.

## Project structure

```
Run.ipynb            Results for all ten experiments (tables, figures, explanations)
run.py               Runs or loads several experiments at once
requirements.txt
sgd_experiments/     One script per experiment, shared helpers and the bundled 500-image data file
data_prep/           One-off scripts that rebuilt sgd_experiments/cifar10h_real500.npz
results/             Created when you run; one timestamped folder per run (not in git)
```

## Experiments

| Exp | File | Question | Main result |
|---|---|---|---|
| A | `B.py` | Train a small ReLU network on the Runge curve | Fits the curve; provides the trained network for B and C |
| B | `B.py` | Same minimum, identical vs conflicting labels | Identical labels: zero noise. Conflicting labels: noise. Conflicting pairs always sampled together cancel: zero noise. |
| C1 | `C.py` | Does it matter where the conflicts are? | Same loss, about 8× more noise at the edges, where the network is more sensitive |
| C2 | `C.py` | Conflict behind a switched-off ReLU | Positive loss but exactly zero noise |
| D | `D.py` | 500 CIFAR-10H images: individual votes vs mean labels | Mean labels: zero noise. Votes: noise from images people disagreed on |
| D2 | `D2.py` | Same, with an exact vs imperfect fit | Extra noise from votes is the same either way |
| D3 | `D3.py` | Last layer only vs hidden layer + last layer | Counting the hidden layer makes the noise about 350× larger |
| E | `E.py` | Constant vs decaying learning rate, started at the minimum | Decay only helps when there is noise at the minimum (votes, or an imperfect fit); exact fit with mean labels stays at the minimum either way |
| F | `F.py` | D2 with binary cross-entropy | Same pattern |
| G | `G.py` | D2 with a 10-class softmax and label smoothing | Same pattern |

**Naming vs the proposal (v2):** code **E** is the proposal's **H** (learning-rate decay), and **C2** is the proposal's **E** (inactive ReLU).

Shared helpers in `sgd_experiments/`: `core_model.py` (model, per-record gradients, Jacobian, noise estimate), `plotting.py`, `vote_noise.py` and `vote_runner.py` (D2–G), `linear_solution.py`, `plotting_png.py`.

## How to run

Install the dependencies from the project folder:

```bash
python -m pip install -r requirements.txt
```

**Notebook:** open `Run.ipynb`. It already contains the tables and figures from our last full run, so you can read it without running anything.

To run it yourself, set `EXPERIMENTS` and `RERUN` in the first code cell, then click **Run All**:

- `RERUN = True` runs the selected experiments (about 1–2 minutes for all ten) and saves them under `results/`.
- `RERUN = False` shows the newest results already in `results/`. On a fresh copy there are none, so run once with `RERUN = True` first.

**Terminal:**

```bash
python run.py --rerun                     # run all ten experiments
python run.py                             # show the newest saved results
python run.py --tasks E F G --rerun       # run selected experiments
python sgd_experiments/F.py               # run one experiment on its own
python sgd_experiments/D.py --n-images 500 --hidden-width 1000   # D as reported
```

C1 needs B's saved networks: run `B.py` before `C.py`, or use `run.py`, which does it for you. On first use, D downloads CIFAR-10 (about 170 MB), the CIFAR-10H votes and the ResNet-18 weights; later runs reuse them. D2, D3, E, F and G use the bundled `sgd_experiments/cifar10h_real500.npz` and run offline.

## Rebuilding the data file (optional)

`sgd_experiments/cifar10h_real500.npz` holds the 500 selected images' ResNet-18 features and vote counts. To rebuild it:

```bash
python data_prep/prepare_images.py     # downloads and checks the sources, picks the 500 images
python data_prep/extract_features.py   # computes the ResNet-18 features
```

Downloads go to `data_prep/raw/` (not in git).
