# SGD noise experiments: Tasks A and B

Implements the controlled experiments in the COMP0090 proposal. Formulas use plain text.

## Run

Use Python 3.11 or newer and a virtual environment. In PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m sgd_experiments.B
```

You can also open [B.py](sgd_experiments/B.py) and use VS Code's **Run Python File**.
Edit its `DEFAULT_CONFIG` dictionary to change experiment settings.
The only command-line option besides help is `--output-dir`.
Every command-line run saves into a new timestamped subfolder, such as
`results/run_20261211_143000_123456/`, including the first run.
Each folder contains that run's CSV, PDFs and checkpoints.
An explicit `--output-dir` overrides this destination.

To call the runner from Python, supply a complete configuration dictionary:

```python
from pathlib import Path
from sgd_experiments.B import DEFAULT_CONFIG, run

config = {
    **DEFAULT_CONFIG,
    "steps": 200,
    "checkpoint_every": 100,
    "num_minibatch": 512,
}
run(config, Path("results/quick"))
```

Use `make_plots=False` in the Python call to save only the table and checkpoints.

## Task A

Train a scalar ReLU MLP on `r(x) = 1 / (1 + x^2)` using plain minibatch SGD.
Defaults are 129 equally spaced inputs in `[-5, 5]`, hidden widths `(32, 32)`,
5,000 updates, training minibatch size 16, and a constant learning rate of 0.02.
All weights and biases are trainable; computation uses float64 on CPU.

Save the initial model, checkpoints every 1,000 updates, and the final model.
The final checkpoint is named `theta_star.pt` and is saved only once per seed.
The proposal requests A's fitted curve in the appendix.

The domain, architecture, training budget, and number of sampled minibatches
are configurable implementation choices.

## Task B

At each saved checkpoint, let `c_i` be the prediction for input i. Duplicate every
input into two records in both conditions:

| Condition | First target | Second target |
| --- | --- | --- |
| Exact fit | c_i | c_i |
| Active conflict | c_i - delta | c_i + delta |

The default `delta` is 0.1. The objectives satisfy:

```text
L_conflict(theta) = L_exact(theta) + 0.5 * delta^2
```

Both conditions therefore share that checkpoint model as a minimiser, even if A's
original Runge fit was imperfect. B rebuilds its targets and evaluates that fixed model without retraining at every checkpoint.
The default checkpoint steps are 0, 1000, 2000, 3000, 4000 and 5000.
Exact-fit gradient noise should be zero to numerical precision; conflicting
records have cancelling full-dataset gradients but positive minibatch noise.

## Required measurements

At each saved A checkpoint and for both B conditions, hold parameters fixed.
Sample individual records independently with replacement at sizes 1, 4, 16, and 64.
The default is 4,096 minibatches per size, processed in chunks of 256.

```text
loss per example = 0.5 * (prediction - target)^2
g_i = individual loss gradient over all trainable parameters
g_bar = full-dataset average gradient
g_B = average gradient in a sampled minibatch

measured noise = mean over minibatches of ||g_B - g_bar||^2
predicted noise = [sum over N records of ||g_i - g_bar||^2] / (m * N)
```

`||v||^2` is the sum of squared vector components. N counts dataset records:
in B, each original input contributes two records. Conflicting pairs are not
forced into the same minibatch.

Repeat across seeds 0 through 4, varying initialisation and sampling. Report
mean and sample standard deviation across seeds for training loss, full-gradient
norm, measured noise, and covariance-predicted noise. The seed standard deviation
is the error bar required by the proposal. A single-seed debugging run reports
zero standard deviation by convention.

## Saved outputs

Summary results are also printed to the terminal. A fresh run writes only:

| Output | Purpose |
| --- | --- |
| [summary.csv](results/summary.csv) | One table containing all four minibatch sizes and every measured checkpoint, with means and standard deviations |
| [task_a_fit.pdf](results/task_a_fit.pdf) | Fitted Runge curve for the appendix, with variability across seeds |
| [task_b_noise.pdf](results/task_b_noise.pdf) | One page per checkpoint, with one panel per minibatch size (1, 4, 16, 64 by default), comparing measured and predicted B noise with seed error bars |
| [checkpoints/](results/checkpoints/) | Saved A models for reuse in B, C and E |

The B figure shows the two implemented conditions. The proposal's additional
central, edge and inactive conditions belong to C and E and are outside this runner.
The B figure includes every configured minibatch size, with its own labeled panel.

Raw datasets, per-seed CSV dumps, training histories, configuration snapshots,
separate diagnostic files, extra figures and duplicate PNG/PDF exports are not saved.
Intermediate calculations remain in memory. Older output folders are not cleaned up.

## Reuse a checkpoint

```python
from sgd_experiments.core_model import load_checkpoint

model = load_checkpoint("results/checkpoints/seed_0/theta_star.pt")
```

The returned model uses float64 on CPU in evaluation mode. Supply inputs with
shape `(number_of_inputs, 1)` and dtype `torch.float64`.
Checkpoints store model parameters, architecture, seed and step, not optimiser
state for resuming training.

## Verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests cover the shared objective offset, zero exact-fit noise, conflict-gradient
cancellation, covariance/Jacobian predictions, minibatch-gradient calculations,
checkpoint loading, reproducibility, and the minimal output inventory.
