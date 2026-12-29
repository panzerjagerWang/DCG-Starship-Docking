# SPDX-License-Identifier: BSD-3-Clause
"""PPO for the docking task: environment worker processes, a curriculum on the start
distance and a background evaluator.

    ./intouch.sh train --preset corridor --out runs/ppo_corridor --steps 3e7 --workers 6 --envs 128

Beyond RocketSim's ``rocketsim.learn.ppo`` (whose network, normaliser and checkpoint
format are reused, so ``PPOAgent.load`` reads these checkpoints) this adds what the
long episodes need:

  * physics in worker processes (NumPy releases nothing to threads here);
  * reward scaling by the running std of the discounted return, so that the value
    loss cannot swamp the policy gradient in the shared gradient-norm clip;
  * a curriculum: start distances grow from the 20 m hold point to the preset's
    range each time the recent success rate passes a threshold;
  * separate actor and critic optimisers and a KL stop per epoch.

Evaluation runs in its own process on the preset's full start range with the
deterministic policy (seeds >= 1000; held-out seeds are for ``evaluate``). It keeps
``best.pt`` and never holds up the rollouts.
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import pathlib
import time

import numpy as np
import torch
import torch.nn as nn

os.environ.setdefault("OMP_NUM_THREADS", "1")


def _worker(conn, kw, seed):
    import rocket_intouch  # noqa: F401
    from rocketsim.tasks import make
    task = make("docking", seed=seed, **kw)
    try:
        while True:
            cmd, arg = conn.recv()
            if cmd == "step":
                obs, r, te, tr, info = task.step(arg)
                ep = info.get("episode")
                out = {"final_obs": info.get("final_obs")}
                if ep is not None:
                    out["episode"] = {k: ep[k] for k in ("outcome_name", "return", "time", "fuel_kg")}
                conn.send((obs, r, te, tr, out))
            elif cmd == "reset":
                conn.send(task.reset(seed=arg)[0])
            elif cmd == "range":
                task.set_range(*arg)
                conn.send(True)
            elif cmd == "dims":
                conn.send((task.obs_dim, task.act_dim))
            elif cmd == "close":
                break
    finally:
        conn.close()


class Pool:
    def __init__(self, workers: int, envs: int, kw: dict, seed: int):
        ctx = mp.get_context("spawn")
        self.envs = envs
        self.n = workers * envs
        self.pipes, self.procs = [], []
        for i in range(workers):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_worker, args=(b, {**kw, "num_envs": envs}, seed + 1000 * i), daemon=True)
            p.start()
            b.close()
            self.pipes.append(a)
            self.procs.append(p)

    def call(self, cmd, arg=None):
        for c in self.pipes:
            c.send((cmd, arg))
        return [c.recv() for c in self.pipes]

    def reset(self, seed: int) -> np.ndarray:
        for i, c in enumerate(self.pipes):
            c.send(("reset", seed + 1000 * i))
        return np.concatenate([c.recv() for c in self.pipes])

    def step(self, actions: np.ndarray):
        for i, c in enumerate(self.pipes):
            c.send(("step", actions[i * self.envs:(i + 1) * self.envs]))
        res = [c.recv() for c in self.pipes]
        obs = np.concatenate([r[0] for r in res])
        rew = np.concatenate([r[1] for r in res])
        term = np.concatenate([r[2] for r in res])
        trunc = np.concatenate([r[3] for r in res])
        final = None
        if trunc.any():
            final = obs.copy()
            for i, r in enumerate(res):
                if r[4]["final_obs"] is not None:
                    final[i * self.envs:(i + 1) * self.envs] = r[4]["final_obs"]
        eps = [r[4]["episode"] for r in res if "episode" in r[4]]
        return obs, rew, term, trunc, final, eps

    def close(self):
        for c in self.pipes:
            try:
                c.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


def _evaluator(queue, out, kw, episodes):
    """Background: evaluate each checkpoint path sent on the queue, keep the best."""
    from rocketsim.learn.ppo import PPOAgent
    from rocketsim.tasks import make

    from .evaluate import fly_episodes
    torch.set_num_threads(1)
    best = -np.inf
    out = pathlib.Path(out)
    task = make("docking", num_envs=episodes, seed=1000, autoreset=False, **kw)
    while True:
        item = queue.get()
        if item is None:
            break
        path, steps = item
        try:
            agent = PPOAgent.load(path)
            recs = fly_episodes(task, agent, seed=1000 + steps % 997)
        except Exception as ex:  # keep training if an evaluation breaks
            with open(out / "eval.log", "a") as f:
                f.write(f"{steps} failed: {ex}\n")
            continue
        ok = [r for r in recs if r["outcome_name"] == "success"]
        s = {"success_rate": len(ok) / max(len(recs), 1), "mean_return": float(np.mean([r["return"] for r in recs])),
             "outcomes": {o: sum(r["outcome_name"] == o for r in recs) for o in task.OUTCOMES},
             "mean_time": float(np.mean([r["time"] for r in ok])) if ok else None,
             "mean_fuel_kg": float(np.mean([r["fuel_kg"] for r in ok])) if ok else None}
        score = s["success_rate"] * 1000.0 + s["mean_return"]
        line = {"steps": steps, "success": s["success_rate"], "return": s["mean_return"], "outcomes": s["outcomes"],
                "time": s["mean_time"], "fuel": s["mean_fuel_kg"]}
        with open(out / "eval.jsonl", "a") as f:
            f.write(json.dumps(line) + "\n")
        if score > best:
            best = score
            ck = torch.load(path, map_location="cpu", weights_only=False)
            ck["eval"] = s
            torch.save(ck, out / "best.pt")


def train(preset: str, out: str, steps: float = 3e7, workers: int = 6, envs: int = 128, rollout: int = 128,
          epochs: int = 5, minibatches: int = 8, lr: float = 3e-4, gamma: float = 0.998, lam: float = 0.97,
          clip: float = 0.2, vf: float = 0.5, seed: int = 0, hidden=(256, 256), log_std0: float = -0.7,
          target_kl: float = 0.02, config: dict | None = None, eval_every: float = 3e6, eval_episodes: int = 96,
          device: str = "cpu", threads: int = 4, curriculum=(20.0, 1.25, 0.8), init: str | None = None,
          end_std: float = 0.08, burn_in: float = 0.0) -> dict:
    from rocketsim.learn.ppo import ActorCritic, RunningNorm
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    outp = pathlib.Path(out)
    outp.mkdir(parents=True, exist_ok=True)
    kw = {"preset": preset, "config": config}
    pool = Pool(workers, envs, kw, seed)
    N = pool.n
    obs_dim, act_dim = pool.call("dims")[0]
    dev = torch.device(device)
    model = ActorCritic(obs_dim, act_dim, hidden, log_std0).to(dev)
    norm = RunningNorm(obs_dim)
    if init:
        ck0 = torch.load(init, map_location="cpu", weights_only=False)
        model.load_state_dict(ck0["model"])
        norm.load(ck0["norm"])
    opt_pi = torch.optim.Adam(list(model.pi.parameters()) + [model.log_std], lr=lr, eps=1e-5)
    opt_v = torch.optim.Adam(model.v.parameters(), lr=lr, eps=1e-5)
    meta = {"task": "docking", "preset": preset, "config": config, "obs_dim": obs_dim, "act_dim": act_dim,
            "hidden": list(hidden), "seed": seed, "gamma": gamma, "lr": lr, "init": init}
    (outp / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    ctx = mp.get_context("spawn")
    eq = ctx.Queue()
    ev = ctx.Process(target=_evaluator, args=(eq, str(outp), kw, eval_episodes), daemon=True)
    ev.start()
    # Curriculum over the start distance, up to the preset's range.
    import rocket_intouch  # noqa: F401
    from rocketsim.tasks import make
    _t = make("docking", num_envs=1, preset=preset, config=config)
    target = list(_t.cfg["start"]["range"])
    far_mode = _t.cfg["start"]["mode"] == "far"
    del _t

    def range_lo(hi):
        # From around the station a start never lies inside the keep-out sphere.
        return target[0] if far_mode else min(hi * 0.5, target[0])

    level = 1.0
    if curriculum and target[1] > curriculum[0]:
        hi = min(curriculum[0], target[1])
        pool.call("range", (range_lo(hi), hi))
        level = hi / target[1]
    else:
        curriculum = None
    obs = pool.reset(seed)
    norm.update(obs)
    ret_rms = RunningNorm(1)
    disc = np.zeros(N)
    log = open(outp / "progress.csv", "w", newline="")
    writer = csv.writer(log)
    writer.writerow(["steps", "update", "time_s", "ep_return", "success", "episodes", "std", "kl", "level", "hi_range", "outcomes"])
    n_updates = int(steps) // (N * rollout)
    t0 = time.time()
    recent = []
    returns = []
    total_eps = 0
    next_eval = eval_every
    hi_range = float(curriculum[0]) if curriculum else float(target[1])
    since_promo = 0
    for upd in range(1, n_updates + 1):
        frac = 1.0 - (upd - 1) / n_updates
        for o in (opt_pi, opt_v):
            for g in o.param_groups:
                g["lr"] = lr * frac
        B_obs = np.zeros((rollout, N, obs_dim), np.float32)
        B_act = np.zeros((rollout, N, act_dim), np.float32)
        B_logp = np.zeros((rollout, N), np.float32)
        B_rew = np.zeros((rollout, N), np.float32)
        B_done = np.zeros((rollout, N), np.float32)
        B_val = np.zeros((rollout + 1, N), np.float32)
        B_boot = np.zeros((rollout, N), np.float32)
        outcomes = {}
        for t in range(rollout):
            o_n = norm(obs)
            with torch.no_grad():
                ot = torch.as_tensor(o_n, dtype=torch.float32, device=dev)
                d = model.dist(ot)
                a = d.sample()
                logp = d.log_prob(a).sum(-1)
                v = model.value(ot)
            act = a.cpu().numpy()
            obs2, rew, term, trunc, final, eps = pool.step(act)
            disc = gamma * disc + rew
            ret_rms.update(disc[:, None])
            scale = float(np.sqrt(ret_rms.var[0] + 1e-8))
            done = term | trunc
            disc = np.where(done, 0.0, disc)
            B_obs[t], B_act[t], B_logp[t], B_val[t] = o_n, act, logp.cpu().numpy(), v.cpu().numpy()
            B_rew[t] = np.clip(rew / scale, -20.0, 20.0)
            B_done[t] = done.astype(np.float32)
            if trunc.any() and final is not None:
                with torch.no_grad():
                    fv = model.value(torch.as_tensor(norm(final), dtype=torch.float32, device=dev)).cpu().numpy()
                B_boot[t] = np.where(trunc & ~term, fv, 0.0)
            for ep in eps:
                returns += list(ep["return"])
                for nm in ep["outcome_name"]:
                    recent.append(nm == "success")
                    outcomes[nm] = outcomes.get(nm, 0) + 1
                    total_eps += 1
                    since_promo += 1
            obs = obs2
            norm.update(obs)
        recent = recent[-400:]
        returns = returns[-400:]
        with torch.no_grad():
            B_val[rollout] = model.value(torch.as_tensor(norm(obs), dtype=torch.float32, device=dev)).cpu().numpy()
        adv = np.zeros((rollout, N), np.float32)
        last = np.zeros(N, np.float32)
        for t in reversed(range(rollout)):
            nt = 1.0 - B_done[t]
            delta = B_rew[t] + gamma * (B_val[t + 1] * nt + B_boot[t]) - B_val[t]
            last = delta + gamma * lam * nt * last
            adv[t] = last
        ret = adv + B_val[:-1]
        bo = torch.as_tensor(B_obs.reshape(-1, obs_dim), device=dev)
        ba = torch.as_tensor(B_act.reshape(-1, act_dim), device=dev)
        blp = torch.as_tensor(B_logp.reshape(-1), device=dev)
        badv = torch.as_tensor(adv.reshape(-1), device=dev)
        bret = torch.as_tensor(ret.reshape(-1), device=dev)
        n = bo.shape[0]
        mb = n // minibatches
        kl = 0.0
        for ep_i in range(epochs):
            perm = torch.randperm(n, device=dev)
            kls = []
            for k in range(minibatches):
                idx = perm[k * mb:(k + 1) * mb]
                d = model.dist(bo[idx])
                lp = d.log_prob(ba[idx]).sum(-1)
                ratio = (lp - blp[idx]).exp()
                a_ = badv[idx]
                a_ = (a_ - a_.mean()) / (a_.std() + 1e-8)
                pg = -torch.min(ratio * a_, ratio.clamp(1 - clip, 1 + clip) * a_).mean()
                opt_pi.zero_grad()
                pg.backward()
                nn.utils.clip_grad_norm_(list(model.pi.parameters()) + [model.log_std], 0.5)
                # A residual policy starts as a good controller: the critic learns its value first.
                if upd * N * rollout > burn_in:
                    opt_pi.step()
                with torch.no_grad():
                    # Exploration comes down on a schedule: the deterministic policy is the product.
                    model.log_std.clamp_(max=float(np.log(end_std + (np.exp(log_std0) - end_std) * frac)))
                vl = 0.5 * (model.value(bo[idx]) - bret[idx]).pow(2).mean() * 2.0 * vf
                opt_v.zero_grad()
                vl.backward()
                nn.utils.clip_grad_norm_(model.v.parameters(), 0.5)
                opt_v.step()
                kls.append(float((blp[idx] - lp).mean().detach()))
            kl = float(np.mean(kls))
            if target_kl is not None and kl > 1.5 * target_kl:
                break
        steps_done = upd * N * rollout
        succ = float(np.mean(recent)) if recent else float("nan")
        r_mean = float(np.mean(returns)) if returns else float("nan")
        std = float(model.log_std.detach().exp().mean())
        # Curriculum step.
        if curriculum and hi_range < target[1] and since_promo >= 3 * pool.n // 2 and len(recent) >= 200 and succ >= curriculum[2]:
            hi_range = min(hi_range * curriculum[1], target[1])
            pool.call("range", (range_lo(hi_range), hi_range))
            since_promo = 0
            recent = recent[-100:]
        writer.writerow([steps_done, upd, round(time.time() - t0, 1), r_mean, succ, total_eps, std, kl, level, hi_range,
                         json.dumps(outcomes)])
        log.flush()
        if upd % 5 == 0 or upd == n_updates:
            print(f"[{steps_done / 1e6:7.2f}M] ret {r_mean:8.2f} succ {succ:5.2f} std {std:.3f} kl {kl:.4f} hi {hi_range:6.1f} "
                  f"({steps_done / (time.time() - t0):.0f} steps/s) {outcomes}", flush=True)
        if steps_done >= next_eval or upd == n_updates:
            next_eval += eval_every
            sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            ck = {"model": sd, "norm": norm.state_dict(), **meta, "steps": steps_done}
            path = outp / "last.pt"
            tmp = outp / "last.pt.tmp"
            torch.save(ck, tmp)
            tmp.replace(path)
            snap = outp / f"snap_{steps_done // 1000000:04d}M.pt"
            torch.save(ck, snap)
            eq.put((str(snap), steps_done))
    eq.put(None)
    ev.join()
    pool.close()
    log.close()
    return {"out": str(outp)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="final")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=float, default=3e7)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--envs", type=int, default=128)
    ap.add_argument("--rollout", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--eval-every", type=float, default=3e6)
    ap.add_argument("--log-std", type=float, default=-0.7)
    ap.add_argument("--end-std", type=float, default=0.08)
    ap.add_argument("--config", default=None, help="JSON overrides of the task config")
    ap.add_argument("--init", default=None, help="start from this checkpoint")
    ap.add_argument("--no-curriculum", action="store_true")
    ap.add_argument("--curriculum-from", type=float, default=20.0, help="first upper limit of the start distance")
    ap.add_argument("--burn-in", type=float, default=0.0, help="steps with the actor frozen, for the critic to learn")
    a = ap.parse_args(argv)
    train(a.preset, a.out, a.steps, a.workers, a.envs, a.rollout, lr=a.lr, gamma=a.gamma, seed=a.seed, device=a.device,
          threads=a.threads, eval_every=a.eval_every, log_std0=a.log_std, config=json.loads(a.config) if a.config else None,
          init=a.init, curriculum=None if a.no_curriculum else (a.curriculum_from, 1.25, 0.8), end_std=a.end_std,
          burn_in=a.burn_in)


if __name__ == "__main__":
    main()
