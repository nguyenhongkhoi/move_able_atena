"""Trace ranked antenna layouts and test top-four supervision for the VQC."""
import argparse
import copy
from pathlib import Path

import torch
from torch.nn import functional as F

from common.logger import read_csv, write_csv
from study_motion_mask_proposers import CONDITIONS, MaskProposer, MaskStudy
from study_motion_ranked_joint import candidate_targets, movement, pick


class ShortlistStudy(MaskStudy):
    def load_original(self):
        for kind in ("fourier", "vqc"):
            saved = torch.load(self.args.proposers / f"{kind}.pt", map_location=self.device, weights_only=True)
            model = MaskProposer(kind, saved["input_dim"]).to(self.device)
            model.load_state_dict(saved["model"])
            self.proposers[kind] = model.eval().requires_grad_(False)

    def fit_followups(self, observations, labels):
        new = labels[:, 1:]
        best, indices = new.topk(4, dim=1)
        supported = new.new_zeros(new.shape).scatter_(1, indices, F.softmax(best / .15, dim=1))
        full = F.softmax(labels / .25, dim=1)
        epochs = 1 if self.args.smoke else 20
        for name, target in (("vqc_more", full), ("vqc_shortlist", supported)):
            model = copy.deepcopy(self.proposers["vqc"]).requires_grad_(True).train()
            opt = torch.optim.AdamW(model.parameters(), lr=.002)
            generator = torch.Generator(device=self.device).manual_seed(0)
            for _ in range(epochs):
                for ids in torch.randperm(len(observations), device=self.device, generator=generator).split(128):
                    scores = model(observations[ids])
                    if name == "vqc_shortlist":
                        scores = scores[:, 1:]
                    loss = -(target[ids] * F.log_softmax(scores, dim=1)).sum(dim=1).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    opt.step()
            self.proposers[name] = model.eval().requires_grad_(False)
            torch.save(dict(model=model.state_dict(), input_dim=observations.shape[1], kind="vqc"),
                       self.out / f"{name}.pt")
            print("FIT_DONE", name, len(observations), "examples", epochs, "epochs", flush=True)

    @torch.no_grad()
    def trace(self, method, condition):
        env, policy = self.setup(method, condition, 1)
        obs = env.reset(seed=200000, p_max_dBm=30., mu_a=self.cfg["csi"]["mu_a"], keep_positions=False)
        slots, positions = [], []
        for slot in range(3 if self.args.smoke else env.N_s):
            initial_pos = env.T
            gradient, original, masks, ranks, shortlist, estimated, choice = policy.decision(env, obs)
            gains = candidate_targets(env, [env.T, *shortlist], .5)[0, 1:]
            index = choice.item()
            placed, eta, repair = movement(env, shortlist[index])
            for i, target in enumerate(shortlist):
                projected, _, _ = movement(env, target)
                mask = -1 if i == 0 else masks[0, i-1].item()
                for antenna in range(env.N):
                    positions.append(dict(slot=slot, candidate=i, chosen=(i == index), antenna=antenna,
                        mask=mask, active_bit="" if i == 0 else (mask >> antenna) & 1,
                        x_before=initial_pos[0,antenna,0].item(), y_before=initial_pos[0,antenna,1].item(),
                        dx_gradient=gradient[0,antenna,0].item(), dy_gradient=gradient[0,antenna,1].item(),
                        x_raw=target[0,antenna,0].item(), y_raw=target[0,antenna,1].item(),
                        x_projected=projected[0,antenna,0].item(), y_projected=projected[0,antenna,1].item()))
            obs, _, _, _, info = env.step_controls(T_raw=pick(shortlist, choice))
            torch.testing.assert_close(env.T, placed)
            slots.append(dict(slot=slot, ranker_candidate=original.item(), masks=" ".join(map(str,masks[0].tolist())),
                proposal_scores=" ".join(f"{ranks[0, int(mask)-1].item():.6g}" for mask in masks[0]),
                estimated_scores=" ".join(f"{v:.6g}" for v in estimated[0].tolist()),
                true_gains=" ".join(f"{v:.6g}" for v in gains.tolist()), chosen=index,
                chosen_mask=-1 if index == 0 else masks[0,index-1].item(),
                eta=eta.item(), repair=repair.item(), rate=info["R_sum_covert"].item(), viol=info["viol"].item()))
        name = method.split("+")[0]
        write_csv(self.out / f"trace_slots_{condition}_{name}.csv", slots)
        write_csv(self.out / f"trace_positions_{condition}_{name}.csv", positions)
        print("TRACE_DONE", condition, name, len(slots), flush=True)

    def load_paired_references(self):
        for condition in CONDITIONS:
            for name in ("rank256", "fourier", "vqc"):
                rows = read_csv(self.args.proposers / f"episodes_{condition}_{name}+base.csv")
                keys = [(row["seed"], row["instance"]) for row in rows]
                expected = [(seed, i) for seed in range(200000, 200004) for i in range(50)]
                if keys != expected:
                    raise ValueError(f"Reference rows do not match the paired bank for {name}")
                import numpy as np
                self.results[condition, name+"+base"] = np.array([row["rate"] for row in rows])

    def run(self):
        self.load_original()
        for condition in CONDITIONS:
            for name in ("fourier", "vqc"):
                self.trace(name+"+base", condition)
        self.fit_followups(*self.dataset(train=True))
        self.dataset(train=False)
        write_csv(self.out / "oracle.csv", self.oracle)
        if not self.args.smoke:
            self.load_paired_references()
        for condition in CONDITIONS:
            if self.args.smoke:
                for name in ("fourier", "vqc"):
                    self.sample(name+"+base", condition)
            for name in ("vqc_more", "vqc_shortlist"):
                self.sample(name+"+base", condition)
                for baseline in ("vqc", "fourier"):
                    self.contrast(condition, name+"+base", baseline+"+base")
            self.contrast(condition, "vqc_shortlist+base", "vqc_more+base")
            self.trace("vqc_shortlist+base", condition)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--ranker", required=True, type=Path)
    parser.add_argument("--proposers", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.task = "vqc_shortlist"
    args.terminal = None
    ShortlistStudy(args).run()
