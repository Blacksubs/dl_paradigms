# Deep Learning Paradigms

Four small Python training examples demonstrate supervised, unsupervised, reinforcement, and hybrid learning. The scripts use MNIST, Fashion-MNIST, and Gymnasium's CartPole-v1 environment. Training histories are visualized as SVG charts without a plotting-library dependency.

## Learning approaches

| Approach | Example | What it demonstrates | Main metric |
| --- | --- | --- | --- |
| Supervised | MLP classifier on MNIST | Learning digit classes from labeled images | Cross-entropy loss and training accuracy |
| Unsupervised | Autoencoder on Fashion-MNIST | Learning to reconstruct images without using their labels | Reconstruction mean squared error (MSE) |
| Reinforcement | DQN on CartPole-v1 | Learning actions from environment rewards with epsilon-greedy exploration and replay memory | Episode reward |
| Hybrid | VAE-style model and classifier on MNIST | Image reconstruction and classification together; 10 examples per 100-example batch contribute to classification loss | Total, generative, and discriminative losses |

## Requirements and setup

Python 3.11 was used for the recorded run. From the repository root, create and activate a virtual environment, then install the dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy gymnasium torch torchvision
```

For CUDA acceleration, install the PyTorch and Torchvision builds appropriate for your CUDA setup using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). The scripts automatically select CUDA, Apple Silicon MPS, or CPU when available.

> **Layout note:** Three scripts are currently stored in `.venv\data`. The repository tracks only those Python files there; the rest of `.venv` is ignored. The commands below assume they are run from the repository root.

## Run the examples

Run each example separately:

```powershell
python .\supervised.py
python .\.venv\data\unsupervised.py
python .\.venv\data\reinforcement.py
python .\.venv\data\hybrid.py
```

MNIST and Fashion-MNIST are downloaded automatically if needed. Dataset files go under `data/`, which is excluded from Git. Each script trains for two epochs; the CartPole example runs 120 episodes. The SVG charts are saved under `plots/`.

The shared chart implementation is in [`visualization.py`](./visualization.py). It uses the Python standard library and writes SVG line charts:

- Supervised: `supervised_loss.svg` and `supervised_accuracy.svg`
- Unsupervised: `unsupervised_reconstruction_mse.svg`
- Reinforcement: `reinforcement_episode_rewards.svg` (episode rewards and a 10-episode moving average)
- Hybrid: `hybrid_training_losses.svg`

## Recorded training results

These are results from one completed CPU run, not guaranteed targets:

| Approach | Recorded results |
| --- | --- |
| Supervised | Training loss: 0.4255 → 0.2372; training accuracy: 88.02% → 93.04% |
| Unsupervised | Fashion-MNIST reconstruction MSE: 0.0368 → 0.0193 |
| Reinforcement | CartPole episode rewards: 62 at episode 40, 299 at episode 80, and 168 at episode 120 |
| Hybrid | Total loss: 0.7292 → 0.4148; generative loss: 0.2050 → 0.1498; discriminative loss: 0.5242 → 0.2651 |

The supervised accuracy and reconstruction/hybrid losses are measured on training data; no held-out test evaluation is included. CartPole rewards are stochastic and the recorded checkpoints are individual episodes, not averages. Runs are not seeded, so results vary.

## Visualizations and report

- [Open the visualization dashboard](./training_visualizations.html)
- [View the full PDF report](./learning_approaches_full_report.pdf)
- [View the full HTML report](./learning_approaches_full_report.html)

The committed SVGs in [`plots/`](./plots/) show the recorded results. Running the scripts again regenerates the corresponding training-history charts.
