# Running MCTRA

## Setup

Use Python 3.10 or later and a PyTorch environment suitable for the server.

```bash
pip install -e ./core
pip install -r supplementary_experiments/requirements.txt
pip install -r two_hop/requirements.txt
mkdir -p outputs supplementary_experiments/data
```

## Extraction and evaluation

Start an OpenAI-compatible model endpoint and configure `core/configs/main.json`. Prepare the input JSONL, relation schema, training demonstrations and reference JSONL.

```bash
mctra --input data/test.jsonl --schema data/schema.json --demonstrations data/demonstrations.json --config core/configs/main.json --output outputs/predictions.jsonl --events-dir outputs/events
mctra-evaluate --predictions outputs/predictions.jsonl --references data/references.jsonl --schema data/schema.json --matching source_rules --output outputs/metrics.json
```

Use `--matching exact` for exact matching. Predictions contain triples, scores and trajectories. References contain `sample_id` and `gold_triples`. Evaluation requires identical sample IDs. Failed samples are recorded explicitly and must be resolved before reporting complete-run metrics.

## E1-E3

Set dataset and result paths in `supplementary_experiments/config.yaml`.

```bash
python supplementary_experiments/e1_e3_candidate_audit.py --glob 'outputs/events/*/_supp/events.jsonl' --out outputs/e1_e3.json
python supplementary_experiments/e1_sample_groups.py --round R1
python supplementary_experiments/e2_replay.py --glob 'outputs/events/*/_supp/events.jsonl' --model MODEL_NAME --base_url http://127.0.0.1:8000/v1
```

E1 reports signal associations and group differences; E3 reports paired sample changes and operation audits; E2 reports matched-state update quality and cost. Repeat group analysis for R2/R3. E2 reads relation schemas from event metadata; use `--schemas schemas.json` to supply a dataset-to-relation-array mapping when needed.

## Ablation and K sensitivity

Use `experiments/run.py` with `--experiment ablation` or `--experiment k`. The manifest specifies evaluation IDs and three rounds of training demonstration IDs. See `experiments/README.md` for commands. Use the same `--shared-reference` directory to share Full/K=6 predictions between experiments.

## Two-hop evaluation

Prepare benchmark data and three-round extracted graphs using the layout in `two_hop/kg_io.py`.

```bash
export MCTRA_PROJECT_ROOT=/root/autodl-tmp
python two_hop/two_hop.py --out outputs/two_hop.json
```

The script evaluates composed-relation ranking over 50 seeds. Use `--methods ExpFlow` for MCTRA only; ExpFlow is its output-directory identifier.
