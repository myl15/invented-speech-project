"""Run every per-experiment visualisation script on one experiment.

    python notebooks/run_all.py runs/split --seed 3 --out runs/figures/split
    python notebooks/run_all.py runs/split --seed 3 --out runs/figures/split --dry-run

`experiment` is the shared prefix of the experiment's seed folders: runs/split means
runs/split_seed0, runs/split_seed1, ... Only finished seeds (with checkpoint.pt) are used.

Scripts over all finished seeds:  attribute_acquisition.py, compositional_prediction.py
Scripts on the --seed run only:   lexicon_timeline.py, attribute_signatures.py,
                                  perceptual_space.py

Not included: compare_conditions.py, which compares several experiments (run it on the
analyze.py output folders), and analyze.py itself.
A failing script is reported and the rest still run.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def seed_dirs(experiment: Path) -> dict[int, Path]:
    """{seed: folder} for every <experiment>_seed<N> folder."""
    out = {}
    for d in experiment.parent.glob(f"{experiment.name}_seed*"):
        m = re.fullmatch(rf"{re.escape(experiment.name)}_seed(\d+)", d.name)
        if m and d.is_dir():
            out[int(m.group(1))] = d
    return dict(sorted(out.items()))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="\n".join(__doc__.split("\n")[1:]))
    p.add_argument("experiment", type=Path,
                   help="prefix of the seed folders, e.g. runs/split for runs/split_seed*")
    p.add_argument("--seed", type=int, required=True,
                   help="representative seed for the single-run scripts")
    p.add_argument("--out", type=Path, required=True, help="output folder for all figures")
    p.add_argument("--dry-run", action="store_true", help="print the commands without running")
    args = p.parse_args()

    seeds = seed_dirs(args.experiment)
    if not seeds:
        p.error(f"no folders matching {args.experiment}_seed*")
    finished = {s: d for s, d in seeds.items() if (d / "checkpoint.pt").exists()}
    unfinished = sorted(set(seeds) - set(finished))
    if unfinished:
        print(f"skipping unfinished seeds (no checkpoint.pt): {unfinished}")
    if not finished:
        p.error("no finished seeds")
    if args.seed not in finished:
        p.error(f"seed {args.seed} is not a finished seed of {args.experiment} "
                f"(finished: {sorted(finished)})")
    rep = finished[args.seed]
    all_runs = [str(d) for d in finished.values()]
    out = args.out

    jobs = [
        ("attribute_acquisition", all_runs, out / "attribute_acquisition.png"),
        ("compositional_prediction", all_runs, out / "compositional_prediction.png"),
        ("lexicon_timeline", [str(rep)], out / f"lexicon_timeline_{rep.name}.png"),
        ("attribute_signatures", [str(rep)], out / f"attribute_signatures_{rep.name}.png"),
        ("perceptual_space", [str(rep)], out / f"perceptual_space_{rep.name}.png"),
    ]
    print(f"{args.experiment}: seeds {sorted(finished)}, representative seed {args.seed}, "
          f"figures -> {out}\n")
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)

    results = []
    for name, runs, target in jobs:
        cmd = [sys.executable, str(HERE / f"{name}.py"), *runs, "--out", str(target)]
        print(f"=== {name}\n    {' '.join(cmd[1:])}", flush=True)
        if args.dry_run:
            continue
        t0 = time.time()
        res = subprocess.run(cmd)
        results.append((name, res.returncode, time.time() - t0))

    if results:
        print("\nsummary:")
        for name, code, secs in results:
            print(f"  {'ok    ' if code == 0 else 'FAILED'} {name:<26} {secs:6.1f} s")
        if any(code for _, code, _ in results):
            sys.exit(1)


if __name__ == "__main__":
    main()
