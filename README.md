# Agentic Misalignment grader audit: data and statistics

This repository has five folders.

- `raw/`: the inputs the scripts read, other than the saved runs: our labels for 120 runs, the answers our monitor models gave (free text removed), and per-run tables the scripts derive from the saved runs. See `raw/README.md`.
- `analysis/`: the scripts that rebuild every table, and `run_all.py`, which runs them all in order. They use only the Python standard library. Most need the saved runs by Ardy Haroen and Florian Lorkowski, which are not included; `analysis/README.md` says where to get them and how to run everything.
- `results/`: the tables, one CSV per question. `results/README.md` defines every column.
- `figures/`: seven charts drawn only from `results/`, as PNG and SVG, and the script that draws them. See `figures/README.md`.
- `prompts/`: the prompt text our monitor experiments sent, copied exactly from the scripts that made the calls. `prompts/README.md` says which experiments and results tables each file belongs to.

## License

The code (the `.py` files) is under the MIT License, in `LICENSE`. The data, results, figures and prompts are under CC BY 4.0, in `LICENSE-DATA`. The saved runs by Ardy Haroen and Florian Lorkowski are not in this repo and are not covered by either license.
