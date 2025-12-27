# eval_policy_basilisk.py
import numpy as np
from stable_baselines3 import SAC

from sat_env_basilisk import SatDynBasiliskEnv


def run_episode(env, model=None, deterministic=True, angle_range="full"):
    obs, _info = env.reset(options={"angle_range": angle_range})

    terminated = False
    truncated = False
    ep_r = 0.0

    while not (terminated or truncated):
        if model is None:
            action = np.zeros(3, dtype=np.float32)  # baseline -> g0
        else:
            action, _ = model.predict(obs, deterministic=deterministic)

        obs, r, terminated, truncated, info = env.step(action)
        ep_r += float(r)

    return ep_r, info


def summarize(infos):
    success = np.array([i.get("done_success", False) for i in infos], dtype=bool)
    settling = np.array([i.get("settlingTime", np.nan) for i in infos], dtype=float)
    effort = np.array([i.get("effort", np.nan) for i in infos], dtype=float)
    final_acc = np.array([i.get("finalAccuracy", np.nan) for i in infos], dtype=float)
    epR = np.array([i.get("episodeReward", np.nan) for i in infos], dtype=float)

    settling = np.where(settling < 0, np.nan, settling)

    out = {
        "success_rate": float(np.mean(success)),
        "settlingTime_mean": float(np.nanmean(settling)),
        "effort_mean": float(np.nanmean(effort)),
        "finalAccuracy_mean_deg": float(np.nanmean(final_acc)),
        "episodeReward_mean": float(np.nanmean(epR)),
    }
    return out


def evaluate(env, model, n_episodes=50, angle_range="full", deterministic=True):
    infos = []
    for _ in range(n_episodes):
        _ep_r, info = run_episode(env, model=model, deterministic=deterministic, angle_range=angle_range)
        infos.append(info)
    return summarize(infos)


if __name__ == "__main__":
    model_path = "agents/sac/dynMult_basilisk_fromscratch_1Msteps.zip"

    print("Loading model:", model_path)
    model = SAC.load(model_path)

    print("\nBASILISK EVAL (200 eps)")

    # -------- Baseline (fresh env) --------
    env = SatDynBasiliskEnv()
    base_stats = evaluate(env, model=None, n_episodes=200, angle_range="full")
    env.close()
    print("BASELINE:", base_stats)

    # -------- Policy (fresh env) --------
    env = SatDynBasiliskEnv()
    pol_stats = evaluate(env, model=model, n_episodes=50, angle_range="full", deterministic=True)
    env.close()
    print("POLICY:", pol_stats)
