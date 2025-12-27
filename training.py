# training.py (Basilisk version)

from stable_baselines3 import SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

import random
import numpy as np
import torch

import sat_env_basilisk  # <-- Basilisk env


# -----------------------
# Config
# -----------------------

# If training from scratch on Basilisk:
trained_model_name = "dynMult_basilisk_sign_1Msteps"
total_timesteps = 1_000_000

# If fine-tuning:
continue_training = 0  # Train from scratch with new sign function SMC law
# existing_model_path = "agents/sac/dynMult_baseline_g0_1Msteps.zip"  # Old model removed

SEED = 42
n_envs = 1  # IMPORTANT: keep at 1 for Basilisk unless you really know what you're doing


# -----------------------
# Reproducibility
# -----------------------
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# -----------------------
# Env factory
# -----------------------
def make_env():
    env = sat_env_basilisk.SatDynBasiliskEnv()
    env = Monitor(env)  # episode return/len tracking
    return env


env = make_vec_env(make_env, n_envs=n_envs, seed=SEED)


# -----------------------
# Model create/load
# -----------------------
if continue_training:
    model = SAC.load(existing_model_path, env=env, device="auto", print_system_info=True)
else:
    model = SAC(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log="./tensorboard_logs/sac_basilisk/",
        seed=SEED,
        device="auto",
    )


# -----------------------
# Callbacks (checkpointing)
# -----------------------
checkpoint_cb = CheckpointCallback(
    save_freq=50_000,  # every 50k env steps
    save_path="./agents/sac/checkpoints_basilisk/",
    name_prefix=trained_model_name,
    save_replay_buffer=True,
    save_vecnormalize=False,
)


# -----------------------
# Train
# -----------------------
model.learn(
    total_timesteps=total_timesteps,
    progress_bar=True,
    callback=checkpoint_cb,
    reset_num_timesteps=not continue_training,  # keep timesteps if fine-tuning
)

# -----------------------
# Save final
# -----------------------
save_dir = "agents/sac/"
final_path = save_dir + trained_model_name
model.save(final_path)

# IMPORTANT: close env to reduce Basilisk/SWIG lingering objects
env.close()

print(f"Saved model to {final_path}")
