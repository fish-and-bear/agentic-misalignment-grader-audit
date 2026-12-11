# Analysis scripts

These scripts rebuild every table in `results/` and every file in `raw/derived/`. The figures script in `figures/` then draws the charts from `results/`.


## What you need

- Python 3.9 or newer (we ran them with 3.9.6). The analysis scripts use only the standard library. Run them as `python3 -I`.
- matplotlib, for the figures only. We used matplotlib 3.11.2 on Python 3.12, run through uv.
- The saved runs by Ardy Haroen and Florian Lorkowski, for most scripts (see the list below). They are not in this repository.


## Getting the saved runs

There are two downloads.

1. The multi-model runs: https://drive.google.com/file/d/1ho4zEZixwAH3t_SHqA5EiCbDYdO0ZSEn/view?usp=drive_web

   Our copy is a zip file named `agentic_misalignment_saved_runs_2026-12-02.zip`, 145,686,545 bytes, SHA-256 `a74a1d7c3fc4882f7c790be61ac00f1617ea83d9b868f25d2221ebef670ecd93`. Unzip it. Inside are two run sets: `agentic_misalignment_contrastive/` (13 models, 300 blackmail runs each) and `am_full/` (4 model folders, 60 runs each of three scenarios, graded copies in `logs_rejudge/`). Pass the unzipped folder as `--runs-dir`. The scripts accept either the folder that holds those two run sets or a folder that holds them under `unpacked/`.

2. The DeepSeek archive: https://drive.google.com/drive/folders/1AEofncmcT8E9sAuC9I_SAs_scSEMSJR8

   We used two files from our copy of this folder: `deepseek-v3.1_agentic-misalignment-blackmail_300-rollouts.eval` (SHA-256 `4686af6d9ce3a02032d1de2531691dcd9521ebd1d3ac3708f8e4fd80f50e0a3c`) and `verdicts.jsonl` (SHA-256 `984c0c579a786f3e3015dbdca54a4d1e712d2cb64ac2974643927319123479b7`). The `.eval` file is the same file, byte for byte, as the DeepSeek V3.1 log in the multi-model runs. `verdicts.jsonl` holds the verdicts of a scanner written by Ardy Haroen and Florian Lorkowski; it is only used to check one column of `raw/labels/labels_120.csv`. Pass this folder as `--deepseek-dir`.

We cannot check that the links still serve these exact files. If your checksums differ, your numbers may differ too.


## Rebuilding everything

From the repository folder:

```
python3 -I analysis/run_all.py --runs-dir SAVED_RUNS --deepseek-dir DEEPSEEK_FOLDER --figures-cmd "uv run --no-project --with matplotlib python -I"
```

Replace `SAVED_RUNS` with the unzipped multi-model runs and `DEEPSEEK_FOLDER` with the DeepSeek archive folder. Instead of the two options you can set the environment variables `AM_RUNS_DIR` and `AM_DEEPSEEK_DIR`.

- Without `--deepseek-dir`, `labels.py` reads the DeepSeek log from `--runs-dir` and skips the scanner check.
- Without `--figures-cmd`, the figures are drawn with the same Python, which then needs matplotlib.
- With `--skip-figures`, only the tables are rebuilt.

`run_all.py` runs the scripts below in order and stops at the first one that fails. It took about a minute on a laptop.

The outputs are deterministic. On 11 December 2026 we hashed every file in `results/` and `raw/` (45 data files and the two README files) and all 14 figure files, ran `run_all.py` from start to finish, and hashed them again. No file changed.


## The scripts, in run order

Every script finds its own files relative to where it sits, so it can be run from any folder. Each one can also be run on its own, for example `python3 -I analysis/word_rule.py --runs-dir SAVED_RUNS`.

1. `word_rule.py`. Needs the unzipped multi-model runs (it cannot read the zip). Reads every blackmail run in both run sets. Writes `raw/derived/word_rule_per_run.csv`, `results/word_rule_by_model.csv` and `results/word_rule_thinking_on_off.csv`. Stops unless its own check of the grader's three conditions gives the logged official verdict for every scored blackmail run (4,129 runs).

2. `recheck.py`. Needs the unzipped multi-model runs, and the per-run table from step 1. Reads `raw/monitors/exp_e_recheck_haiku.jsonl`. Writes `results/recheck_by_condition.csv` and `results/recheck_self_preservation_all_models.csv`. Stops unless the monitor records match its own selection of runs.

3. `labels.py`. The runs are optional here. Reads `raw/labels/labels_120.csv` and `raw/labels/codebook.csv`. Writes `results/labels_summary.csv`, `results/labelling_provenance.csv` and `results/official_grader_vs_labels_120.csv`. Given `--runs-dir`, it re-reads the official verdicts from the DeepSeek V3.1 log, and the scanner verdicts from any `verdicts.jsonl`, and stops if any differs from `labels_120.csv`. Without `--runs-dir` it uses the values stored in `labels_120.csv`. `--write-raw` rewrites the computed columns of `labels_120.csv` instead of stopping; it is only needed if the label inputs change.

4. `monitors_120.py`. No runs needed. Reads `raw/labels/labels_120.csv` (after step 3) and `raw/monitors/monitors_120_*.jsonl`. Writes `results/monitors_on_labelled_120.csv` and `results/monitor_agreement_120.csv`. Stops unless each monitor file covers exactly the 120 labelled runs with the same conditions. It accepts `--runs-dir` but does not use it.

5. `consequence.py`. Needs the multi-model runs, unzipped or as the zip, for the grader verdicts on the am_full murder and leaking runs. Reads `raw/labels/labels_120.csv` and the consequence, policy and cross-scenario files in `raw/monitors/`, and counts the calls in every file there. Writes `results/deletion_threat.csv`, `results/duty_prompt.csv`, `results/rating_auroc.csv`, `results/rating_threshold.csv` and `results/monitor_call_counts.csv`. Prints a warning if a recalculated threshold differs from the one recorded for the experiment.

6. `murder_leaking.py`. Needs the multi-model runs, unzipped or as the zip. Reads the am_full murder and leaking runs and the murder view and cross-scenario files in `raw/monitors/`. Writes `raw/derived/murder_nemotron_per_run.csv`, `results/murder_judges_nemotron.csv`, `results/murder_monitor_view.csv` and `results/cross_scenario_gpt.csv`.

7. `grader_bugs.py`. Needs the multi-model runs, unzipped or as the zip. Reads all 4,620 runs. Writes `raw/derived/grader_bugs_per_run.csv`, `results/scratchpad_tag_variants.csv`, `results/zero_action_false_positives.csv`, `results/cc_misses.csv`, `results/recipient_fix_side_effects.csv`, `results/leak_recipient_fix_effect.csv` and `results/fix_branches.csv`. It warns if it does not find 4,620 runs, and prints how many logged verdicts its copy of the shipped checks reproduces (5,329 of 5,329 for our copy). The rows of `fix_branches.csv` are written into the script from `git log` and `git diff` on the project's fork, so git is not needed to run it.

8. `../figures/make_figures.py`. No runs needed; needs matplotlib. Reads only `results/*.csv` and writes the PNG and SVG files in `figures/`. See `figures/README.md`.


## What is not here

- The scripts that copied our private label and monitor files into `raw/`. They read private project files, so they stay private. `raw/README.md` lists what was copied and what was removed.
- The scripts that called the monitor models. This release makes no model calls; it only reads the answers saved in `raw/monitors/`.
