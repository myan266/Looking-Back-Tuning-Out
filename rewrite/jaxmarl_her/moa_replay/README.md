# MOA and canonical hindsight replay

**Start with [the five-arm analysis](ANALYSIS.md).** All experiments here concern the speaker–listener trainer in [her_slk.py](../her_slk.py). Include its existing MOA changes when sharing this directory on a branch. No paper files are required.

![MOA message ablation](p1_message_ablation/moa_message_ablation.png)

| Directory | Evidence | Entry point |
|---|---|---|
| [P0 replay interaction](p0_replay_interaction/) | Archived replay methods with and without MOA, three batches of 32 | [Overview](p0_replay_interaction/README.md) |
| [P1 message ablation](p1_message_ablation/) | Fixed CHR, five conditions on the same 32 training keys | [Figure PDF](p1_message_ablation/moa_message_ablation.pdf) · [Means](p1_message_ablation/extra32/five_means.csv) · [Paired effects](p1_message_ablation/extra32/five_effects.csv) |

## Reproduce from saved data

Run from the directory containing this README with Python, NumPy and Matplotlib. Neither command trains agents.

```bash
python3 p1_message_ablation/plot_five.py
python3 p0_replay_interaction/analyze.py
```

The first command validates 20 JSONs and regenerates both five-arm CSVs and the PNG/PDF. The second reads the repository's sibling `../results/` archive. P0 records source hashes in [sources.json](p0_replay_interaction/sources.json).

## Training entry points

Use a JAX environment as described in [P1 notes](p1_message_ablation/README.md). From this directory run the following in a disposable checkout for fresh training. Scripts skip existing nonempty result JSONs. Move the two archived output directories aside in that checkout first. Keep original logs for provenance.

```bash
export PYTHON=python3
"$PYTHON" p1_message_ablation/test_input.py
bash p1_message_ablation/run32.sh
bash p1_message_ablation/extra32.sh
python3 p1_message_ablation/plot_five.py
```

The earlier eight-key pilot (`run.sh`, `results/`) is excluded. The original two-arm report in `confirm32/` covers only logged and replay. The three further arms and five-arm tables are in `extra32/`. Historical output paths in raw JSONs and logs predate the directory move.
