"""Screen three improvements around the fixed Fourier proposer at N=6."""
import argparse
from pathlib import Path

import numpy as np
import torch

from common.logger import read_csv, write_csv
from study_motion_mask_proposers import CONDITIONS, MaskProposer, MaskStudy, ProposedMotion


REFERENCE = "fourier+base"
VARIANTS = {
    "more_masks": dict(shortlist_size=8),
    "two_scales": dict(shortlist_size=2, step_scales=(.6, 1.4)),
    "diverse_masks": dict(diversity_penalty=.35),
}


class FourierSearch(MaskStudy):
    def setup(self, method, condition, batch):
        env, base = super().setup("rank256+base", condition, batch)
        name = method.split("+")[0]
        return env, ProposedMotion(base, self.proposers["fourier"], **VARIANTS.get(name, {}))

    def run(self):
        snapshot = torch.load(self.args.previous / "fourier.pt", map_location=self.device, weights_only=True)
        model = MaskProposer("fourier", snapshot["input_dim"]).to(self.device)
        model.load_state_dict(snapshot["model"])
        self.proposers["fourier"] = model.eval().requires_grad_(False)
        write_csv(self.out / "methods.csv", [
            dict(method=name, masks=options.get("shortlist_size", 4),
                 scales=" ".join(map(str, options.get("step_scales", (1.,)))),
                 diversity_penalty=options.get("diversity_penalty", 0.))
            for name, options in VARIANTS.items()
        ])
        methods = [name + "+base" for name in VARIANTS]
        for condition in CONDITIONS:
            if self.args.smoke:
                self.sample(REFERENCE, condition)
            else:
                ref = read_csv(self.args.previous / f"episodes_{condition}_{REFERENCE}.csv")
                keys = [(row["seed"], row["instance"]) for row in ref]
                expected = [(seed, i) for seed in range(200000, 200004) for i in range(50)]
                if keys != expected:
                    raise ValueError("Saved Fourier results do not match the paired validation bank")
                self.results[condition, REFERENCE] = np.array([row["rate"] for row in ref])
            for name in methods:
                self.sample(name, condition)
                self.contrast(condition, name, REFERENCE)
        torch.set_num_threads(1)
        self.device = torch.device("cpu")
        self.base.to(self.device)
        model.to(self.device)
        self.args.task = "latency"
        self.out = self.out / "timing"
        for name in [REFERENCE, *methods]:
            self.results.pop(("nominal", name), None)
            self.sample(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("source", "ranker", "previous", "out"):
        parser.add_argument("--"+path, required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.task = "fourier_search"
    args.terminal = None
    FourierSearch(args).run()
