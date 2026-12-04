"""Checkpoint diagnostics on the paired MONET validation bank."""
import argparse
import copy
import math
import time
from pathlib import Path

import numpy as np
import torch

from common.config_manager import load_config, set_by_dotted
from common.logger import CSVLogger, read_csv, write_csv
from common.qimarl_protocol import CONDITIONS
from envs import CovertMAEnv
from evaluate_motion_rollout import GSFullPolicy
from study_motion_ranked_joint import (MotionPolicy, MotionCandidates, CandidateRanker,
                                       candidate_targets, movement, true_covert_rate)


class TimedMenu(MotionCandidates):
    def propose(self, env, gradient=None):
        start = time.perf_counter()
        result = super().propose(env, gradient)
        self.propose_ms = 1000 * (time.perf_counter() - start)
        return result


def unique(root, pattern):
    matches = list(root.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected one {pattern} under {root}, found {len(matches)}")
    return matches[0]


class Audit:
    def __init__(self, args):
        self.args = args
        self.root = args.source
        self.out = args.out
        self.out.mkdir(parents=True, exist_ok=False)
        self.device = torch.device("cpu" if args.task == "latency" else "cuda:0")
        prefix = getattr(args, "source_prefix", "")
        self.runs = {name: unique(self.root / (prefix + name), "*/*/summary.csv").parent
                     for name in ("rank_frozen", "rank_joint", "hold_adapt")}
        self.cfg = load_config(self.runs["rank_frozen"] / "config.yaml")
        self.base = CovertMAEnv(self.cfg, n_envs=1, device=self.device, seed=0).frozen_beamformer
        self.states = {name: torch.load(run / "best_model.pt", map_location=self.device, weights_only=False)
                       for name, run in self.runs.items()}
        if args.terminal:
            for name in ("rank_joint","hold_adapt"):
                path = unique(args.terminal / name, "*/*/last_model.pt")
                self.states[name] = torch.load(path, map_location=self.device, weights_only=False)
        write_csv(self.out / "sources.csv", [dict(method=name, source_run=(
            unique(args.terminal / name, "*/*/last_model.pt").parent.name
            if args.terminal and name != "rank_frozen" else run.name),
            selected_round=self.states[name]["round"],beam_updates=self.states[name]["beam_updates"])
            for name,run in self.runs.items()])
        self.episodes = 2 if args.smoke else 200
        self.batch = 2 if args.smoke else 50
        self.results = {}
        self.trajectories = {}

    def setup(self, method, condition, batch):
        cfg = copy.deepcopy(self.cfg)
        for key, value in CONDITIONS.get(condition, {}).items():
            set_by_dotted(cfg, key, value)
        if condition in ("low", "dynamic"):
            cfg["monet"]["P_J_dBm"] = 5.
        if condition == "rho95":
            cfg["monet"]["data_fading_corr"] = .95
        if method == "gs_full":
            cfg["env"].update(obs_target=True, move_deadzone=.1, interface_overrides={
                "bf_mode": "wmmse", "use_margin": False})
        env = CovertMAEnv(cfg, n_envs=batch, device=self.device, seed=0, sampling_device="cpu")
        if method == "gs_full":
            return env, GSFullPolicy(cfg, self.device)
        menu = TimedMenu()
        actor_name, beam_name = method.split("+")
        beam = copy.deepcopy(self.base)
        if beam_name != "base":
            beam.load_state_dict(self.states[beam_name]["beamformer"])
        ranker = None
        if actor_name in ("rank_joint", "rank_frozen"):
            ranker = CandidateRanker(env.obs_dim, env.N, cfg["motion_rank"]["rank_width"], self.device).to(self.device)
            ranker.load_state_dict(self.states[actor_name]["ranker"])
            ranker.normalizer.load_state_dict(self.states[actor_name]["obs_rms"])
        if actor_name == "one":
            policy = menu
        else:
            policy = MotionPolicy("hold_adapt" if actor_name == "hold" else actor_name, beam, menu, ranker)
        env.frozen_beamformer = beam
        env.skip_obs_features = not policy.needs_obs
        return env, policy

    @torch.no_grad()
    def sample(self, method, condition="nominal", diagnostic=False):
        key = (condition, method)
        if key in self.results:
            return
        timing = self.args.task == "latency"
        batch = 1 if timing else self.batch
        episodes = (1 if self.args.smoke else 10) if timing else self.episodes
        env, policy = self.setup(method, condition, batch)
        env.timing = env.profile_ap = timing
        rows, times, curves = [], [], []
        stats = CSVLogger(self.out / "snapshot.csv")
        steps = min(env.N_s, 4) if self.args.smoke else env.N_s
        switch = max(1, (steps // 2 // env.T_b) * env.T_b)
        high = self.setup(method, "unseen_pj", batch)[0] if condition == "dynamic" else None
        for j in range(-int(timing), math.ceil(episodes / batch)):
            seed = 200000 + j
            obs = env.reset(seed=seed, p_max_dBm=30, mu_a=self.cfg["csi"]["mu_a"], keep_positions=False)
            if high:
                high.reset(seed=seed, p_max_dBm=30, mu_a=self.cfg["csi"]["mu_a"], keep_positions=False)
            slots = []
            for t in range(steps):
                if high and t == switch:
                    env.geo, env.blocks, env.mon = high.geo, high.blocks, high.mon
                    obs = env._obs()
                if diagnostic and t % 10 == 0:
                    self.snapshot(env, obs, method, seed, t, stats)
                obs_ms = env.last_obs_time * 1000 if timing else 0.
                start = time.perf_counter()
                ctrl = policy.act(env, obs)
                policy_ms = (time.perf_counter() - start) * 1000
                obs, _, _, _, info = env.step_controls(**ctrl) if isinstance(ctrl, dict) else env.step(ctrl)
                if timing and j >= 0:
                    prop = getattr(getattr(policy, "menu", None), "propose_ms", 0.)
                    times.append((obs_ms + policy_ms + 1000 * env.last_ap_step_time, obs_ms, policy_ms,
                                  prop, env.last_bf_time * 1000, env.last_ap_step_time * 1000))
                slots.append(torch.stack([info["R_sum_covert"], info["viol"].double(), info["disp_max"],
                                          (info["P_w_true"] / env.p_th - 1).clamp_min(0)], dim=1))
            if j < 0:
                continue
            arr = torch.stack(slots, dim=1).cpu().numpy()
            curves.append(arr[:, :, 0])
            for i, episode in enumerate(arr):
                r, v, d, excess = episode.T
                rows.append(dict(method=method, condition=condition, seed=seed, batch=batch, instance=i,
                                 slots=steps, rate=r.mean(), viol=v.mean(), any_viol=int(v.any()),
                                 peak_excess=excess.max(), mean_dist=d.mean(), p95_dist=np.quantile(d,.95),
                                 hold_frac=(d < 1e-9).mean()))
        write_csv(self.out / f"episodes_{condition}_{method}.csv", rows)
        rates = np.array([row["rate"] for row in rows])
        self.results[key] = rates
        self.trajectories[key] = np.concatenate(curves).mean(axis=0)
        CSVLogger(self.out / "summary.csv").write(dict(method=method, condition=condition, episodes=episodes,
            rate=rates.mean(), p10_rate=np.quantile(rates,.1), viol=np.mean([r["viol"] for r in rows]),
            any_viol=np.mean([r["any_viol"] for r in rows]), peak_excess=max(r["peak_excess"] for r in rows),
            hold_frac=np.mean([r["hold_frac"] for r in rows])))
        if times:
            data = np.array(times)
            for k, part in enumerate(("total_ap","observation","policy","menu_proposal","beam","ap_step")):
                CSVLogger(self.out / "latency.csv").write(dict(method=method, part=part, mean_ms=data[:,k].mean(),
                    median_ms=np.median(data[:,k]), p95_ms=np.quantile(data[:,k],.95), slots=len(data)))
        print("DONE", method, condition, rates.mean(), flush=True)

    def snapshot(self, env, obs, driver, seed, t, log):
        menu = MotionCandidates()
        raw = menu.propose(env)
        deltas = (torch.stack(raw,dim=1)-env.T[:,None])/env.dmax
        scores = [menu.score(env,env.T,None)]
        for target in raw[1:]:
            pos, eta, rep = movement(env,target)
            scores.append(eta*menu.score(env,pos,None)-env.rho_rep*rep)
        indices = {"estimated":torch.stack(scores,1).argmax(1)}
        for name, ranker in self.probes.items():
            indices[name] = ranker(obs,deltas).argmax(1)
        for horizon in (0., .5):
            actual = candidate_targets(env,raw,horizon)
            best = actual.max(1).values
            for name, idx in indices.items():
                gain = actual.gather(1,idx[:,None]).squeeze(1)
                log.write(dict(driver=driver, batch_seed=seed, slot=t, width=env.B, future_weight=horizon,
                               scorer=name, best_gain=best.mean().item(), gain=gain.mean().item(),
                               regret=(best-gain).mean().item(), positive_frac=(gain>0).float().mean().item()))
        original = env.frozen_beamformer
        try:
            replay = {}
            for name, beam in self.replay_beams.items():
                env.frozen_beamformer = beam
                replay[name] = true_covert_rate(env,env.T).mean().item()
            CSVLogger(self.out / "fixed_position_replay.csv").write(dict(driver=driver,batch_seed=seed,slot=t,**replay))
        finally:
            env.frozen_beamformer = original

    def contrast(self, condition, left, right):
        diff = self.results[condition,left] - self.results[condition,right]
        rng = np.random.default_rng(399)
        samples = diff[rng.integers(len(diff),size=(4000,len(diff)))].mean(axis=1)
        CSVLogger(self.out / "paired.csv").write(dict(condition=condition,method=left,baseline=right,
            mean_delta=diff.mean(),ci_low=np.quantile(samples,.025),ci_high=np.quantile(samples,.975),
            win_frac=(diff>0).mean(),episodes=len(diff)))

    def run(self):
        focus = ["hold+base","rank_frozen+base","rank_joint+rank_joint","estimated_menu+base","gs_full"]
        task = self.args.task
        if task == "latency":
            torch.set_num_threads(1)
            for name in focus + ["one+base"]:
                self.sample(name)
        elif task == "snapshot":
            self.probes = {n:self.setup(n+"+base","nominal",1)[1].ranker for n in ("rank_frozen","rank_joint")}
            self.replay_beams = {n:self.setup("hold+"+n,"nominal",1)[0].frozen_beamformer
                                 for n in ("base","rank_joint","hold_adapt")}
            for name in ("rank_frozen+base","rank_joint+base","estimated_menu+base"):
                self.sample(name, diagnostic=True)
        elif task == "cross":
            for actor in ("hold","rank_frozen","rank_joint"):
                for beam in ("base","hold_adapt","rank_joint"):
                    name = actor+"+"+beam
                    self.sample(name)
                    self.contrast("nominal",name,"hold+base")
            for name in ("one+base","estimated_menu+base","gs_full"):
                self.sample(name)
            for name in ("rank_frozen+base","rank_joint+rank_joint"):
                for ref in ("one+base","estimated_menu+base","gs_full","hold+hold_adapt"):
                    self.contrast("nominal",name,ref)
        else:
            for condition in ("unseen_pj","dynamic","low","fast_jam","rho95","unseen_aod"):
                for name in focus:
                    self.sample(name,condition)
                    self.contrast(condition,name,"hold+base")
            for name in focus:
                delta = self.trajectories["unseen_pj",name]-self.trajectories["dynamic",name]
                steps=len(delta)
                block=self.cfg["time"]["T_b"]
                switch=max(1,(steps//2//block)*block)
                post=delta[switch:]
                recovered=next((i for i in range(len(post)-4) if np.max(post[i:i+5])<=.3),None)
                CSVLogger(self.out / "dynamic.csv").write(dict(method=name,switch_slot=switch,
                    first_slot_deficit=post[0],signed_cumulative_deficit=post.sum(), recovery_slots=recovered))
                write_csv(self.out / f"curve_{name}.csv", [dict(slot=i,dynamic=a,constant_high=b)
                    for i,(a,b) in enumerate(zip(self.trajectories["dynamic",name],self.trajectories["unseen_pj",name]))])


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--terminal",type=Path)
    p.add_argument("--task",choices=("cross","snapshot","latency","stress"),required=True)
    p.add_argument("--smoke",action="store_true")
    args=p.parse_args()
    Audit(args).run()
