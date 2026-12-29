# SPDX-License-Identifier: BSD-3-Clause
"""PPO on the open AFRL docking benchmark ("Docking-v0" of safe-autonomy-sims 4.2.3) with the benchmark's own
reward, for the comparison with DCG in scripts/afrl_docking.py. Network and PPO settings follow the paper's table
of training settings where Stable-Baselines3 has the same knob.

Training runs on ReplicaVecEnv, many deputies at once with the benchmark's start distribution, dynamics (the exact
zero-order hold of its Clohessy-Wiltshire model), reward and end conditions; `check` compares it step by step with
the benchmark under random actions. The benchmark integrates each step with RK45 in Python (about 4.5 ms a step),
which on the shared machine would take most of a day per policy. Tests fly the benchmark itself.

    python scripts/afrl_ppo.py check
    python scripts/afrl_ppo.py train --config afrl --seed 1 --steps 10000000 --out runs/afrl/ppo_afrl_s1
    python scripts/afrl_ppo.py test --run runs/afrl/ppo_s1 --seeds 10000:11000 --out runs/afrl/test_ppo_s1.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from afrl_docking import (D_MAX_OOB, MASS, R_DOCK, T_MAX, V_VIOL_MAX, cwh_zoh, fly_env, make_env,  # noqa: E402
                          seed_range, summary, v_limit)

from stable_baselines3.common.vec_env.base_vec_env import VecEnv  # noqa: E402

A_PIVOT = np.log(2.0) / 100.0


class ReplicaVecEnv(VecEnv):
    """Docking-v0 for n deputies at once (see the module docstring)."""

    def __init__(self, n, seed=0):
        import gymnasium
        obs_space = gymnasium.spaces.Box(np.array([-np.inf] * 6 + [0.0, 0.0]), np.inf, shape=(8,))
        super().__init__(n, obs_space, gymnasium.spaces.Box(-1, 1, shape=(3,)))
        self.Ad, self.Bd = cwh_zoh()
        self.rng = np.random.default_rng(seed)
        self.x = np.zeros((n, 6))
        self.t = np.zeros(n)
        self.viol = np.zeros(n)
        self.u = np.zeros((n, 3))

    def _polar(self, r, phi, theta):
        return np.stack([r * np.sin(phi) * np.cos(theta), r * np.sin(phi) * np.sin(theta), r * np.cos(phi)], 1)

    def _start(self, idx):
        k = len(idx)
        U = self.rng.uniform
        self.x[idx, :3] = self._polar(U(100, 150, k), U(-np.pi / 2, np.pi / 2, k), U(0, 2 * np.pi, k))
        self.x[idx, 3:] = self._polar(U(0, 0.8, k), U(-np.pi / 2, np.pi / 2, k), U(0, 2 * np.pi, k))
        self.t[idx] = 0.0
        self.viol[idx] = 0.0

    def _obs(self):
        d = np.linalg.norm(self.x[:, :3], axis=1)
        s = np.linalg.norm(self.x[:, 3:], axis=1)
        return np.concatenate([self.x, s[:, None], v_limit(d)[:, None]], 1).astype(np.float32)

    def reset(self):
        self._start(np.arange(self.num_envs))
        return self._obs()

    def step_async(self, actions):
        self.u = np.clip(np.asarray(actions, float), -1.0, 1.0)

    def step_wait(self):
        d0 = np.linalg.norm(self.x[:, :3], axis=1)
        s0 = np.linalg.norm(self.x[:, 3:], axis=1)
        self.x = self.x @ self.Ad.T + self.u @ self.Bd.T
        self.t += 1.0
        d = np.linalg.norm(self.x[:, :3], axis=1)
        s = np.linalg.norm(self.x[:, 3:], axis=1)
        vl = v_limit(d)
        dock, safe = d < R_DOCK, s < vl
        tout, oob = self.t > T_MAX, d > D_MAX_OOB
        r = (2.0 * (np.exp(-A_PIVOT * d) - np.exp(-A_PIVOT * d0)) - np.abs(s - s0) / MASS + np.minimum(vl - s, 0.0)
             + np.where(dock & safe, 2.0 - self.t / T_MAX, 0.0) - tout - (dock & ~safe) - oob)
        self.viol += np.maximum(s - vl, 0.0)
        term = dock
        trunc = tout | oob | (self.viol > V_VIOL_MAX)
        done = term | trunc
        obs = self._obs()
        infos = [{} for _ in range(self.num_envs)]
        idx = np.flatnonzero(done)
        for i in idx:
            infos[i]["terminal_observation"] = obs[i].copy()
            infos[i]["TimeLimit.truncated"] = bool(trunc[i] and not term[i])
        if len(idx):
            self._start(idx)
            obs[idx] = self._obs()[idx]
        return obs, r.astype(np.float32), done, infos

    def close(self):
        pass

    def get_attr(self, attr_name, indices=None):
        return [getattr(self, attr_name)] * self.num_envs

    def set_attr(self, attr_name, value, indices=None):
        setattr(self, attr_name, value)

    def env_method(self, method_name, *args, indices=None, **kwargs):
        return [None] * self.num_envs

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs

    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed)
        return [seed] * self.num_envs


def check(n_ep=5, seed=0):
    """Step the replica and the benchmark from the same starts under the same random actions."""
    env = make_env()
    rep = ReplicaVecEnv(1)
    rng = np.random.default_rng(seed)
    worst = dict(obs=0.0, rew=0.0)
    steps = same_end = 0
    for ep in range(n_ep):
        o, _ = env.reset(seed=ep)
        rep.reset()
        rep.x[0] = o[:6]
        while True:
            a = rng.uniform(-1, 1, 3).astype(np.float32) * (0.2 if rng.random() < 0.8 else 1.0)
            o, r, te, tr, _ = env.step(a)
            rep.step_async(a[None])
            ro, rr, rd, ri = rep.step_wait()
            steps += 1
            if rd[0]:
                ro = ri[0]["terminal_observation"][None]
            worst["obs"] = max(worst["obs"], float(np.abs(ro[0] - o).max()))
            worst["rew"] = max(worst["rew"], float(abs(rr[0] - r)))
            if te or tr or rd[0]:
                same_end += int(bool(te or tr) == bool(rd[0]))
                break
    print(f"{steps} steps over {n_ep} episodes, max |obs diff| {worst['obs']:.2e}, max |reward diff| {worst['rew']:.2e},"
          f" same end {same_end} of {n_ep}")


OBS_SCALE = np.array([100.0] * 3 + [0.5] * 5, np.float32)


def scaled(venv):
    """The observation scaling of the benchmark's own training configuration (configs/docking/agent.yml of
    safe-autonomy-sims): position over 100 m, velocity over 0.5 m/s; the speed and its limit take the velocity scale."""
    from stable_baselines3.common.vec_env import VecEnvWrapper

    class Scaled(VecEnvWrapper):
        def reset(self):
            return self.venv.reset() / OBS_SCALE

        def step_wait(self):
            o, r, d, info = self.venv.step_wait()
            for i in info:
                if "terminal_observation" in i:
                    i["terminal_observation"] = i["terminal_observation"] / OBS_SCALE
            return o / OBS_SCALE, r, d, info
    return Scaled(venv)


# "paper": the settings of the paper's table of training settings. "afrl": the PPO settings of the benchmark's own
# docking experiment (configs/docking/rllib.yml and tune.yml: gamma 0.968559, lambda 0.928544, batches of 1200 steps
# with 30 passes, 10 million steps; RLlib defaults for the rest: learning rate 5e-5, clip 0.3, two layers of 256, tanh).
CONFIGS = {
    "paper": dict(envs=64, n_steps=256, minibatches=8, epochs=5, lr=3e-4, gamma=0.999, lam=0.97, clip=0.2, kl=0.02,
                  obs="running", reward_norm=True),
    "afrl": dict(envs=8, n_steps=150, minibatches=1, epochs=30, lr=5e-5, gamma=0.968559, lam=0.928544, clip=0.3,
                 kl=None, obs="fixed", reward_norm=False),
}


def make(seed):
    def f():
        import gymnasium
        import safe_autonomy_sims.gym  # noqa: F401
        from stable_baselines3.common.monitor import Monitor
        env = Monitor(gymnasium.make("Docking-v0"))
        env.reset(seed=seed)
        return env
    return f


def train(a):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import VecMonitor, VecNormalize
    c = CONFIGS[a.config]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(dict(c, config=a.config, steps=a.steps, seed=a.seed), open(out / "config.json", "w"), indent=1)
    torch.set_num_threads(1)
    venv = VecMonitor(ReplicaVecEnv(c["envs"], seed=1000 * a.seed))
    if c["obs"] == "running":
        venv = VecNormalize(venv, norm_obs=True, norm_reward=c["reward_norm"], gamma=c["gamma"])
    else:
        venv = scaled(venv)
    model = PPO("MlpPolicy", venv, seed=a.seed, learning_rate=c["lr"], n_steps=c["n_steps"],
                batch_size=c["envs"] * c["n_steps"] // c["minibatches"], n_epochs=c["epochs"], gamma=c["gamma"],
                gae_lambda=c["lam"], clip_range=c["clip"], target_kl=c["kl"], max_grad_norm=0.5,
                policy_kwargs=dict(net_arch=[256, 256], activation_fn=torch.nn.Tanh), device="cpu", verbose=0,
                tensorboard_log=None)
    t0 = time.time()
    log = []
    every = max(1, 160_000 // (c["envs"] * c["n_steps"]))

    class Log(CheckpointCallback):
        def _on_rollout_end(self):
            ep = [e for e in self.model.ep_info_buffer]
            if ep:
                log.append(dict(steps=int(self.num_timesteps), t=round(time.time() - t0),
                                ret=float(np.mean([e["r"] for e in ep])), len=float(np.mean([e["l"] for e in ep]))))
                if len(log) % every == 0:
                    json.dump(log, open(out / "log.json", "w"))
                    print(log[-1], flush=True)

    cb = Log(save_freq=max(a.steps // 10 // c["envs"], 1), save_path=str(out / "ckpt"), name_prefix="ppo",
             save_vecnormalize=c["obs"] == "running")
    model.learn(total_timesteps=a.steps, callback=cb)
    model.save(out / "last")
    if c["obs"] == "running":
        venv.save(str(out / "last_vecnorm.pkl"))
    json.dump(log, open(out / "log.json", "w"))
    print(f"trained {a.steps} steps in {time.time() - t0:.0f} s")


def actor(run):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    model = PPO.load(Path(run) / "last", device="cpu")
    cfg = Path(run) / "config.json"
    obs = json.load(open(cfg))["obs"] if cfg.exists() else "running"
    if obs == "running":
        vn = VecNormalize.load(str(Path(run) / "last_vecnorm.pkl"), DummyVecEnv([make(0)]))
        vn.training = False
        norm = lambda o: vn.normalize_obs(o)  # noqa: E731
    else:
        norm = lambda o: o / OBS_SCALE  # noqa: E731

    def act(obs_, first):
        return model.predict(norm(obs_[None].astype(np.float32)), deterministic=True)[0][0]
    return act


def test(a):
    sd = seed_range(a.seeds)
    res, trajs = fly_env(actor(a.run), sd, a.record)
    s = summary(res, sd)
    s["run"] = a.run
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(s, open(a.out, "w"), indent=1)
    if trajs:
        np.savez(Path(a.out).with_suffix(".traj.npz"), *trajs)
    print({k: s[k] for k in ("success", "dv", "t", "viol", "status")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "train", "test"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=10_000_000)
    ap.add_argument("--config", choices=list(CONFIGS), default="paper")
    ap.add_argument("--run")
    ap.add_argument("--seeds", default="10000:11000")
    ap.add_argument("--record", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    {"check": lambda a: check(), "train": train, "test": test}[a.cmd](a)


if __name__ == "__main__":
    main()
