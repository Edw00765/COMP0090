# COMP0090 – Minibatch SGD noise

Can minibatch noise disappear at a minimum even when labels conflict? We tested this with small examples and real votes from CIFAR-10H.

## Project structure

- `Run.ipynb` shows our results for all ten experiments.
- `run.py` lets us run several experiments together.
- `sgd_experiments/` contains the scripts, helper functions and image features. The helpers run automatically.
- `results/` stores the tables and plots from each run.

## How to run

To view the saved results, open `Run.ipynb` and leave `RERUN = False`.

Before rerunning, install the dependencies from the project folder.

```bash
python -m pip install -r requirements.txt
```

In the first code cell, edit the `EXPERIMENTS` list, set `RERUN = True` and click **Run All**.

To run E (learning rate decay) on its own, use the terminal.

```bash
python sgd_experiments/E.py
```

This runs E, F and G together.

```bash
python run.py --tasks E F G --rerun
```

D may download data on the first run. D2, D3, E, F and G use the included `cifar10h_real500.npz` file and can run independently offline.
