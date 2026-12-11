#!/usr/bin/env python3
# Rebuilds every table in results/ and raw/derived/, then the figures: python3 -I analysis/run_all.py --runs-dir DIR
import argparse
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "analysis"


def run(label, cmd):
    print("== %s" % label, flush=True)
    start = time.time()
    done = subprocess.run(cmd, cwd=str(ROOT))
    if done.returncode != 0:
        raise SystemExit("%s failed with exit code %d" % (label, done.returncode))
    print("   %s finished in %.0f s" % (label, time.time() - start), flush=True)


def main():
    ap = argparse.ArgumentParser(description="Runs every analysis script in order, then the figures script.")
    ap.add_argument("--runs-dir", default=os.environ.get("AM_RUNS_DIR"),
                    help="Ardy Haroen and Florian Lorkowski's saved runs, unzipped (default: AM_RUNS_DIR)")
    ap.add_argument("--deepseek-dir", default=os.environ.get("AM_DEEPSEEK_DIR"),
                    help="folder with the DeepSeek V3.1 300-run .eval and verdicts.jsonl (default: AM_DEEPSEEK_DIR, "
                         "else --runs-dir)")
    ap.add_argument("--figures-cmd", default=None,
                    help="command that runs Python with matplotlib, for example \"uv run --no-project --with "
                         "matplotlib python -I\" (default: this Python)")
    ap.add_argument("--skip-figures", action="store_true", help="rebuild the tables only")
    args = ap.parse_args()
    if not args.runs_dir:
        ap.error("give --runs-dir or set AM_RUNS_DIR")
    runs_dir = str(Path(args.runs_dir).expanduser().resolve())
    deepseek_dir = str(Path(args.deepseek_dir).expanduser().resolve()) if args.deepseek_dir else runs_dir

    py = [sys.executable, "-I"]
    steps = [
        ("word_rule.py", ["--runs-dir", runs_dir]),
        ("recheck.py", ["--runs-dir", runs_dir]),
        ("labels.py", ["--runs-dir", deepseek_dir]),
        ("monitors_120.py", []),
        ("consequence.py", ["--runs-dir", runs_dir]),
        ("murder_leaking.py", ["--runs-dir", runs_dir]),
        ("grader_bugs.py", ["--runs-dir", runs_dir]),
    ]
    for script, extra in steps:
        run(script, py + [str(ANALYSIS / script)] + extra)

    if args.skip_figures:
        return
    fig_py = shlex.split(args.figures_cmd) if args.figures_cmd else py
    if subprocess.run(fig_py + ["-c", "import matplotlib"], cwd=str(ROOT)).returncode != 0:
        raise SystemExit("matplotlib not found; pass --figures-cmd, for example "
                         "--figures-cmd \"uv run --no-project --with matplotlib python -I\"")
    run("figures/make_figures.py", fig_py + [str(ROOT / "figures" / "make_figures.py")])


if __name__ == "__main__":
    main()
