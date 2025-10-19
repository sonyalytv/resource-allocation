# Resource Allocation with MCTS and RL

## Overview

This project implements a simplified resource allocation system using **Monte Carlo Tree Search (MCTS)** which is guided by a **reinforcement learning policy and value network**. It supports:
* Multiple homogeneours resources (e.g., servers);
* One-time tasks defined by duration, reward, and deadline;
* Tasks arriving dynamically over time.
It is inspired by the paper *"Learning Robust Scheduling with Search and Attention" by D. Sandberg et al.*, and combines MCTS and RL for higher performance, stability, and effectiveness.


## Table of Contents
- [Overview](#overview)
- [Installation](#installation)
- [Configurations](#configurations)
- [Run Training](#run-training)
- [Evaluation](#evaluation)
- [Areas of Improvement](#areas-of-improvement)


## Installation

1. Clone the repository.
2. Install dependencies:
```bash
pip install -r requirements.txt
```


## Configurations

You can modify `config.py` to set:
* `R_RESOURCES` - number of resources
* `N_TASKS` - max number of tasks
* `MAX_TIME` - simulation time
* MCTS parameters: `C_PUCT`, `MCTS_SIMULATIONS`
* Training parameters: `TRAIN_EPISODES`, `TRAIN_PERIOD`, `LR`, `BATCH_SIZE`, `EPOCHS`
* Device: `DEVICE = "cpu"` or `"cuda"`

For fundamental changes `Resource` and `Tasks` can be updated correspondingly to have different parameters in the `env/`.


## Run Training
First, change `config.py` if necessary, then run the main script:
```bash
python main.py
```
* Episodes info is logged to the console and `logs/training_log.csv`.
* Gantt charts are provided every `PLOT_PERIOD` episodes.
* Training loss plots are saved to `logs/images/` after each training.
* Model checkpoints are saved as `checkpoint.pth` to `checkpoints/`.

![[Example of Training Loss Curve]](images/Loss_curve.png)
<p align="center" style="font-style:italic">
Example of Training Loss Curve
</p>

## Evaluation
To evaluate the model run on a small number of episodes:
```bash
python main.py --eval
```
A checkpoint from `checkpoints/` will be taken, you can change `use_mcts` parameter to `False` if you want to observe only network results. **Gantt charts** will be plotted for each episode.

![[Example of Gantt chart]](images/Gantt_chart.png)
<p align="center" style="font-style:italic">
Example of Gantt chart
</p>


## Areas of Improvement
Currently, this is minimal working version, and there are several problems that can be subject for future work on the project:
* More detailed and precise environment generation. Now tasks are generated randomly, which cannot fully represent real-world conditions.
* For large `N_TASKS`, the `encode_state` function can output very long vectors, so it may require implementing a more complex algorithm.
* The system of rewards was greatly simplified for simplicity of implementation, it can be updated for each unique use case.
* For now, deep-copying of the environment for each simulation is used, which can be slow for combinatorially large state-action spaces.