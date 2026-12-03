"""Detached validation dispatcher. Each child gets its own log and working output."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from common.logger import read_csv, write_csv


class Batch:
    def __init__(self, source, small):
        self.source = source.resolve(strict=True)
        self.small = small
        self.root = Path("audit_smoke" if small else "audit_full").resolve()
        self.root.mkdir()
        self.logs = Path("logs").resolve()

    def invoke(self, name, entry, args, cpu=False):
        path = self.logs / (self.root.name + "_" + name + ".log")
        env = os.environ.copy()
        env.update(OMP_NUM_THREADS="1" if cpu else "4", MKL_NUM_THREADS="1" if cpu else "4",
                   OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1")
        if not cpu:
            mem = subprocess.check_output(["nvidia-smi","--query-gpu=memory.free","--format=csv,noheader,nounits"],text=True)
            if int(mem.splitlines()[0]) < 3000:
                raise RuntimeError("Insufficient GPU memory for "+name)
        with path.open("x", encoding="utf-8") as log:
            proc = subprocess.Popen([sys.executable,"-u","code/Rl_code/"+entry,*map(str,args)],
                                    stdout=log,stderr=subprocess.STDOUT,env=env)
            print("START",name,"PID",proc.pid,"LOG",path,flush=True)
            if proc.wait():
                raise RuntimeError(f"{name} failed; see {path}")
        print("DONE",name,flush=True)

    def audit(self, task, terminal=False):
        name = task+("_terminal" if terminal else "")
        args = ["--task",task,"--source",self.source,"--out",self.root/name]
        if terminal:
            args += ["--terminal",self.root/"terminal"]
        if self.small:
            args += ["--smoke"]
        self.invoke(name,"audit_ranked_motion.py",args,task=="latency")

    def fit(self, name, entry, root, config, seed, antennas, extra):
        args=["--config","code/Rl_code/configs/"+config+".yaml","--experiment","monet_fd",
              "--device","cuda:0","--seed",seed,"--set",f"system.N={antennas}",
              "--set",f"runtime.results_root={root.as_posix()}",*extra]
        if self.small:
            args+=["--smoke_test"]
        self.invoke(name,entry,args)
        files=list(root.glob("*/*/summary.csv"))
        if len(files)!=1:
            raise RuntimeError("Missing summary for "+name)
        return files[0].parent

    def rank(self, name, variant, seed, n, beam, root):
        return self.fit(name,"study_motion_ranked_joint.py",root,"monet_motion_ranked_joint",seed,n,
                        ["--variant",variant,"--set","env.frozen_beamformer_checkpoint="+beam.as_posix()])

    def terminal(self, beam):
        for name in ("rank_joint","hold_adapt"):
            self.rank("terminal_"+name,name,0,6,beam,self.root/"terminal"/name)
        self.audit("cross",True)
        self.audit("snapshot",True)

    def repeat(self, variant, beam):
        runs=[next((self.source/variant).glob("*/*/summary.csv"))]
        for seed in (1,2):
            tag=variant+"_s"+str(seed)
            path=self.rank(tag,variant,seed,6,beam,self.root/tag)
            runs.append(path/"summary.csv")
        rows=[read_csv(file)[0] for file in runs]
        write_csv(self.root/(variant+"_seeds.csv"),rows)

    def dimension(self,n):
        prefix="N"+str(n)
        base=self.fit(prefix+"_beam","beamforming_pilot.py",self.root/(prefix+"_beam"),
                      "monet_mmse_beamforming_pilot",0,n,[])
        ck=base/"best_model.pt"
        if not ck.exists():
            ck=base/"last.pt"
        repair=self.fit(prefix+"_repair","evaluate_beamforming_trajectory.py",self.root/(prefix+"_repair"),
                        "monet_beamforming_leakage_repair",0,n,["--checkpoint",ck])
        beam=repair/"finetuned_leakage_projected.pt"
        for variant in ("rank_frozen","rank_joint","hold_adapt","estimated_menu"):
            self.rank(prefix+"_"+variant,variant,0,n,beam,self.root/(prefix+"_"+variant))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--source",type=Path,required=True)
    args=ap.parse_args()
    from common.config_manager import load_config
    smoke=Batch(args.source,True)
    for task in ("cross","snapshot","latency","stress"):
        smoke.audit(task)
    print("SMOKE_ALL_PASS",flush=True)
    full=Batch(args.source,False)
    config=load_config(next((full.source/"rank_frozen").glob("*/*/config.yaml")))
    beam=Path(config["env"]["frozen_beamformer_checkpoint"])
    errors=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        work=[pool.submit(full.audit,task) for task in ("cross","snapshot","stress")]
        work.append(pool.submit(full.terminal,beam))
        work.extend(pool.submit(full.repeat,name,beam) for name in ("rank_frozen","rank_joint"))
        work.extend(pool.submit(full.dimension,n) for n in (4,8))
        for future in work:
            try:
                future.result()
            except Exception:
                errors.append(traceback.format_exc())
                print(errors[-1],flush=True)
    full.audit("latency")
    if errors:
        raise RuntimeError(f"{len(errors)} failed groups")
    print("ALL_DONE",flush=True)
