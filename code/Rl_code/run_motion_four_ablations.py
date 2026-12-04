"""Launch the four independent ranked-motion experiments and measure CPU latency last."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from run_ranked_validation_audit import Batch


def run_group(batch, args, group, antennas=6):
    source = args.source if antennas == 6 else args.audit
    name = group if antennas == 6 else f"N{antennas}_{group}"
    flags = ["--group", group, "--source", source, "--out", batch.root / name]
    if antennas != 6:
        flags.extend(["--source-prefix", f"N{antennas}_"])
    if group == "beam":
        flags.extend(["--terminal", args.audit / "terminal"])
    if batch.small:
        flags.append("--smoke")
    batch.invoke(name, "study_ranked_motion_ablations.py", flags, cpu=group == "timing")


def run_parallel(batch, args, cases):
    errors = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        work = {pool.submit(run_group, batch, args, *case): case for case in cases}
        for future in as_completed(work):
            try:
                future.result()
            except Exception as exc:
                errors.append(f"{work[future]}: {exc}")
                print("FAILED", errors[-1], flush=True)
    if errors:
        raise RuntimeError("\n".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    args = parser.parse_args()
    groups = [(name,) for name in ("rerank", "horizon", "pga", "beam")]
    smoke = Batch(args.source, True)
    run_parallel(smoke, args, groups)
    run_group(smoke, args, "timing")
    print("SMOKE_ALL_PASS", flush=True)
    full = Batch(args.source, False)
    run_parallel(full, args, groups + [("rerank", 4), ("rerank", 8)])
    run_group(full, args, "timing")
    print("ALL_DONE", flush=True)
