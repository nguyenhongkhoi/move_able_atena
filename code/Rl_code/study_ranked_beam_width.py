"""Matched MONET N=6 beamformer width ablation with fixed ranker weights."""
import argparse
import copy
from pathlib import Path

import torch

from audit_ranked_motion import Audit
from beamforming_pilot import update_beamformer
from common.config_manager import save_yaml
from common.logger import CSVLogger, write_csv
from envs.beamforming import project_power
from networks.neural_beamforming import NeuralBeamformer
from study_motion_ranked_joint import CandidateRanker, movement


NAMES = ("base", "width_original", "width_double")
CONDITIONS = ("nominal", "unseen_aod")


class BeamWidth(Audit):
    def __init__(self, args):
        super().__init__(args)
        if self.cfg["system"]["N"] != 6:
            raise ValueError("Beam width screening is restricted to N=6")
        self.rank_state = torch.load(args.ranker, map_location=self.device, weights_only=True)
        self.beams = {"base": self.base}

    def setup(self, method, condition, batch):
        if method == "gs_full":
            return super().setup(method, condition, batch)
        _, name = method.split("+")
        env, policy = super().setup("rank_frozen+base", condition, batch)
        ranker = CandidateRanker(env.obs_dim, env.N, self.rank_state["width"], self.device).to(self.device)
        ranker.load_state_dict(self.rank_state["ranker"])
        ranker.normalizer.load_state_dict(self.rank_state["obs_rms"])
        policy.ranker = ranker.eval()
        policy.beam = env.frozen_beamformer = self.beams[name]
        return env, policy

    def stats(self, name, model):
        return dict(model=name, width=model.net[0].out_features,
                    parameters=sum(p.numel() for p in model.parameters()),
                    phase_ranker=self.args.ranker.parent.parent.name,
                    projection_ridge=model.projection_ridge, residual_scale=model.residual_scale)

    def save(self, name, model, updates):
        path = self.out / name
        path.mkdir()
        cfg = copy.deepcopy(self.cfg)
        cfg.setdefault("beam_pilot", {}).update(
            hidden=model.net[0].out_features, mmse_anchor=model.mmse_anchor)
        save_yaml(cfg, path / "config.yaml")
        torch.save(dict(beamformer=model.state_dict(), updates=updates,
                        projection_ridge=model.projection_ridge, residual_scale=model.residual_scale),
                   path / "beam.pt")

    def train_beams(self):
        narrow = copy.deepcopy(self.base)
        width = narrow.net[0].out_features
        torch.manual_seed(0)
        wide = NeuralBeamformer(narrow.n_antennas, narrow.n_users, 2 * width,
                                mmse_anchor=narrow.mmse_anchor).to(self.device)
        wide.projection_ridge = narrow.projection_ridge
        wide.residual_scale = narrow.residual_scale
        with torch.no_grad():
            wide.net[0].weight[:width].copy_(narrow.net[0].weight)
            wide.net[0].bias[:width].copy_(narrow.net[0].bias)
            wide.net[2].weight[:width].zero_()
            wide.net[2].weight[:width, :width].copy_(narrow.net[2].weight)
            wide.net[2].bias[:width].copy_(narrow.net[2].bias)
            wide.net[4].weight[:, width:].zero_()
            wide.net[4].weight[:, :width].copy_(narrow.net[4].weight)
            wide.net[4].bias.copy_(narrow.net[4].bias)
        self.beams.update(width_original=narrow, width_double=wide)
        write_csv(self.out / "models.csv", [self.stats(name, model) for name, model in self.beams.items()])
        env, driver = self.setup("rank256+base", "nominal", 4 if self.args.smoke else 64)
        opts = self.cfg["motion_rank"]
        models = {name: self.beams[name].requires_grad_(True) for name in NAMES[1:]}
        optimizers = {name: torch.optim.AdamW(model.parameters(), lr=opts["beam_lr"])
                      for name, model in models.items()}
        log = CSVLogger(self.out / "train.csv")
        updates = 0
        for seed in range(223000, 223001 if self.args.smoke else 223004):
            obs = env.reset(seed=seed, p_max_dBm=30., mu_a=self.cfg["csi"]["mu_a"], keep_positions=False)
            for _ in range(3 if self.args.smoke else env.N_s):
                with torch.no_grad():
                    control = driver.act(env, obs)
                    position, _, _ = movement(env, control["T_raw"])
                    est = env.est_model(position, normalize_users=True, aod_weight=env.aod_penalty_weight)
                    channels = env.truth(position)["Hc"]
                    noise = env.user_noise(oracle=True)
                    if not updates:
                        torch.testing.assert_close(narrow(env, est), wide(env, est), atol=1e-6, rtol=1e-5)
                updates += 1
                for name, model in models.items():
                    rate, chi = update_beamformer(model, optimizers[name], env, est, channels, noise,
                                                 opts["beam_leakage_penalty"])
                    if updates == 1 or updates % 60 == 0 or self.args.smoke:
                        log.write(dict(update=updates, seed=seed, model=name, train_rate=rate.item(), chi=chi.item()))
                with torch.no_grad():
                    obs, _, _, _, _ = env.step_controls(**control)
            print("TRAIN_DONE", updates, "seed", seed, flush=True)
        for name, model in models.items():
            model.requires_grad_(False).eval()
            self.save(name, model, updates)

    @torch.no_grad()
    def replay(self, condition):
        env, policy = self.setup("rank256+base", condition, self.batch)
        steps = min(env.N_s, 4) if self.args.smoke else env.N_s
        rows = []
        for j in range(self.episodes // self.batch):
            seed = 200000 + j
            obs = env.reset(seed=seed, p_max_dBm=30., mu_a=self.cfg["csi"]["mu_a"], keep_positions=False)
            rates = {name: torch.zeros(env.B, device=env.device, dtype=torch.float64) for name in NAMES}
            violations = {name: torch.zeros_like(rates[name]) for name in NAMES}
            for _ in range(steps):
                control = policy.act(env, obs)
                placed, eta, _ = movement(env, control["T_raw"])
                est = env.est_model(placed, normalize_users=True, aod_weight=env.aod_penalty_weight)
                for name in NAMES:
                    raw = project_power(self.beams[name](env, est), env.p_max)
                    beam, _ = env.chi_rescale(raw, est, torch.full_like(env.p_max, env.p_th))
                    sinr, leakage, _, _ = env._true_slot_sinr_and_leakage(placed, beam, est)
                    valid = leakage <= env.p_th * (1 + 1e-9)
                    rates[name] += torch.where(valid, eta * torch.log2(1 + sinr).sum(dim=1), 0.)
                    violations[name] += (~valid).double()
                obs, _, _, _, _ = env.step_controls(**control)
            for name in NAMES:
                for i, (rate, viol) in enumerate(zip(rates[name].tolist(), violations[name].tolist())):
                    rows.append(dict(model=name, seed=seed, instance=i, rate=rate/steps, viol=viol/steps))
        write_csv(self.out / f"replay_{condition}.csv", rows)
        for name in NAMES:
            group = [row for row in rows if row["model"] == name]
            rate = sum(row["rate"] for row in group) / len(group)
            viol = sum(row["viol"] for row in group) / len(group)
            CSVLogger(self.out / "replay_summary.csv").write(dict(condition=condition, model=name,
                episodes=len(group), rate=rate, viol=viol))
            print("REPLAY_DONE", condition, name, rate, flush=True)

    def run(self):
        self.train_beams()
        for condition in CONDITIONS:
            for name in NAMES:
                self.sample("rank256+" + name, condition)
            self.contrast(condition, "rank256+width_double", "rank256+width_original")
            for name in NAMES[1:]:
                self.contrast(condition, "rank256+" + name, "rank256+base")
            self.replay(condition)
        torch.set_num_threads(1)
        self.device = torch.device("cpu")
        self.beams = {name: model.to(self.device) for name, model in self.beams.items()}
        self.args.task = "latency"
        self.out = self.out / "timing"
        for name in NAMES:
            self.results.pop(("nominal", "rank256+" + name))
            self.sample("rank256+" + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--ranker", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.task = "beam_width"
    args.terminal = None
    BeamWidth(args).run()
