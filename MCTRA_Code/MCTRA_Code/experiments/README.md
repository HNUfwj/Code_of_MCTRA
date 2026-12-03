# Ablation and demonstration-count experiments

Use the installed `mctra` package from this repository. The same extraction, patching, scoring and evaluation interfaces are used for all variants.

| Variant | Setting |
| --- | --- |
| full | Complete MCTRA |
| A1 | Initial extraction without subsequent correction |
| A2 | One fixed unconditional correction over the candidate set |
| A3 | Autonomous correction without VG-DTR scores, feedback or forced interventions |
| M1-M5 | Remove EV, RV, ES, CC or CF, respectively, from computation, feedback, triggers and the active composite |

## Inputs

Supply samples and references as JSONL in the core CLI format. Supply demonstrations as a JSON array, each with `sample_id`, `split: "train"`, `text`, and `triples`. Specify the evaluation and demonstration IDs in a manifest with this structure:

```json
{
  "dataset": "JMERE",
  "evaluation_ids": ["TEST_ID_1", "TEST_ID_2"],
  "demonstration_ids": {
    "R1": {"3": ["TRAIN_IDS"], "6": ["TRAIN_IDS"], "9": ["TRAIN_IDS"]},
    "R2": {"3": ["TRAIN_IDS"], "6": ["TRAIN_IDS"], "9": ["TRAIN_IDS"]},
    "R3": {"3": ["TRAIN_IDS"], "6": ["TRAIN_IDS"], "9": ["TRAIN_IDS"]}
  }
}
```

Replace the placeholders with actual IDs and complete lists. The runner requires 460 JMERE, 550 MNRE or 1,500 MRE-MI evaluation IDs. JMERE must be the entire test set. The same IDs and run-specific six demonstrations are reused across all ablations. The K experiment reads explicit 3/6/9 demonstration lists for each round; no unreported sampling algorithm is assumed. The six-example list must be shared between experiments.

## Run

```bash
pip install -e ./core
python experiments/run.py --experiment ablation --dataset JMERE --samples data/test.jsonl --references data/references.jsonl --demonstrations data/train_demos.json --schema data/schema.json --manifest data/JMERE_manifest.json --config core/configs/main.json --out outputs/JMERE_ablation
python experiments/run.py --experiment k --dataset JMERE --samples data/test.jsonl --references data/references.jsonl --demonstrations data/train_demos.json --schema data/schema.json --manifest data/JMERE_manifest.json --config core/configs/main.json --out outputs/JMERE_k
```

Use `--variants full A1` to run selected ablations. K is 6 for ablations and 3/6/9 for sensitivity; the main CLI retains its six-example default. The runner performs three independent executions, records predictions, events and input IDs, and evaluates only after generation. It writes three-run means and sample standard deviations on the 0-1 scale in `summary.csv` and `summary.json`; multiply by 100 for the paper's table format. Existing prediction files are not overwritten.

## Shared reference and failed samples

Use the same `--shared-reference outputs/shared_full_k6` directory for ablation and K-count runs. Full/K=6 predictions are generated once and reused when dataset, round, sample contents, image hashes, demonstration contents, schema, model configuration and source fingerprint agree. Metrics are evaluated against the supplied references. Prediction integrity is checked before reuse.

Each run writes `failures.json`. Failed samples remain explicitly marked in predictions; processing continues to the next sample. A run with failures is incomplete and does not produce extraction metrics. Three-run means and standard deviations are reported only when all three runs are complete. The main evaluation entry point also rejects predictions containing failed samples.
