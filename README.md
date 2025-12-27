# 🚀 Automatic Gain Tuning of SMC for Spacecraft Attitude Control

This project implements **automatic gain tuning** for a **Sliding Mode Controller (SMC)** in spacecraft attitude control, using **reinforcement learning (RL)**. The goal is to train RL agents to optimize SMC gain parameters and improve control performance under various initial conditions.

We evaluate RL algorithms (SAC), using a custom OpenAI Gym environment that simulates spacecraft attitude dynamics.

---

## Table of Contents

- [Project Structure](#project-structure)
- [Installation](#installation)
- [Environment Details](#environment-details)
- [Running the Project](#running-the-project)
  - [Train an Agent](#train-an-agent)
  - [Monitoring with TensorBoard](#monitoring-with-tensorboard)
  - [Evaluate a Trained Agent](#evaluate-a-trained-agent)

---
## Project Structure

```
.
├── agents/                     # Saved trained agents
│ ├── inactive/              
│ └── sac/                   
├── csv/                        # Learning data saved from TensorBoard
├── img/                        # Evaluation results
│ ├── learningCurve.svg                   
│ └── sac/                   
│   └── exampleAgent/        
│       ├── barplots/        
│       ├── scatterplots/        
│       ├── smcplots/        
│       └── meanValues.csv   
├── tensorboard_logs/           # Logs for TensorBoard visualization
│ └── sac_logs/                   
├── training.py                 # Train the RL agent
├── evaluation.py               # Evaluate trained agents and generate plots
├── sat_env.py                  # Custom Gym environment (spacecraft + SMC)
├── help_functions.py           # Utility functions
└── requirements.txt            # Python dependencies

```

---

## Installation

Install all required dependencies using pip:

```bash
pip install -r requirements.txt
```

---

## Environment Details

- `sat_env.py` defines a custom OpenAI Gym-compatible environment simulating a satellite with Sliding Mode Control (SMC).
- The reward function is designed to reflect **control accuracy**, **control effort** and **settling time**.
- The environment supports SAC (Soft Actor-Critic) via Stable-Baselines3.
- `help_functions.py` contains necessary functions for calculation and plotting.

---

# Running the Project

This section describes how to train an agent, monitor the training process, and evaluate or compare trained agents.

---

## Train an agent:

Training an agent is straightforward. 
At the beginning of `training.py`, you can configure:
- The agent's name
- The number of training episodes

You can also choose to load an existing trained agent and continue training it. In that case, the algorithm must be compatible. The continued training result is saved under a new name so you can compare performance before and after.

To start training, run:

```bash
python training.py
```

Trained agents will be saved in `agents/sac/`.
Agents placed in `agents/inactive/` will not be uploaded to the Git repository.

---

## Monitoring with TensorBoard

You can use TensorBoard to monitor agent training progress — e.g., episodic reward, actor and critic loss, and more.
While it's not true live monitoring, refreshing the TensorBoard page periodically during training offers the same benefit.

You can also review previous training sessions by opening their saved logs.

To view all training sessions:

```bash
tensorboard --logdir tensorboard_logs/
```

For SAC training sessions:

```bash
tensorboard --logdir tensorboard_logs/sac_logs
```

To compare learning curves, export the logs of the episodic reward as CSV files from TensorBoard.\
If an agent has multiple training sessions, download and save all related CSVs in the same folder:

```
.
├── csv/                        
│ ├── sac1/                 # Folder for first SAC agent
│ │  ├── SAC_34.csv         # First training progress of this SAC agent
│ │  └── SAC_35.csv         # Second training progress of this SAC agent
│ └── sac2/                 # Folder for second SAC agent
│    └── SAC_35.csv         # Complete training progress of this SAC agent

```
---

## Evaluate a trained agent:

You can configure different evaluation modes:

- Randomized initial states (SMC plots + scatter plots + CSV file with mean and std values for all parameters)
- Predefined initial states (bar plots)
- Full evaluation (all plot types + CSV file with mean and std values for all parameters)
- Learning curve comparison across multiple agents

Set the agent name and corresponding algorithm in `evaluation.py`.

To generate learning curves, define the agent labels:

```bash
sac_names = ["SAC ideal", "SAC disturbances"]
```
The name sequence must match the structure of the `csv/` folder:
```
.
├── csv/                        
│ ├── sac1/                 # Folder for "SAC ideal"
│ │  ├── SAC_34.csv         
│ │  └── SAC_35.csv         
│ └── sac2/                 # Folder for "SAC disturbances"
│    └── SAC_35.csv         

```

Once everything is configured, run the evaluation:

```bash
python evaluation.py
```

Evaluation results will be saved in `img/sac/` under a created folder named after the agent. \
The image for the learning curves will be saved in `img/learningCurve.svg`.

---