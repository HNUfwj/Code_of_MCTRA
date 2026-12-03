import argparse
import csv
import json
import os
import statistics
from pathlib import Path
from mctra.agent import MCTRA
from mctra.config import load_config
from mctra.metrics import evaluate, read_records
from mctra.tools.llm_client import build_llm_client
VARIANTS = ['full', 'A1', 'A2', 'A3', 'M1', 'M2', 'M3', 'M4', 'M5']
COUNTS = {'JMERE': 460, 'MNRE': 550, 'MRE-MI': 1500}
ROUNDS = ['R1', 'R2', 'R3']

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def select_inputs(samples, references, pool, manifest, dataset, experiment):
    if manifest['dataset'] != dataset:
        raise ValueError('Dataset and manifest must agree')
    ids = [str(x) for x in manifest['evaluation_ids']]
    if len(ids) != COUNTS[dataset] or len(set(ids)) != len(ids):
        raise ValueError('Evaluation IDs must be unique and match the paper subset size')
    if not set(ids) <= samples.keys() or not set(ids) <= references.keys():
        raise ValueError('Missing evaluation samples or references')
    if dataset == 'JMERE' and (set(ids) != samples.keys() or set(ids) != references.keys()):
        raise ValueError('JMERE uses the complete 460-instance test set')
    if set(pool) & set(ids):
        raise ValueError('Training demonstrations cannot overlap evaluation IDs')
    plans = manifest['demonstration_ids']
    if set(plans) != set(ROUNDS):
        raise ValueError('Supply explicit demonstration IDs for R1, R2 and R3')
    ks = [3, 6, 9] if experiment == 'k' else [6]
    for run in ROUNDS:
        for k in ks:
            selected = [str(x) for x in plans[run][str(k)]]
            if len(selected) != k or len(set(selected)) != k or (not set(selected) <= pool.keys()):
                raise ValueError('Invalid training demonstration IDs')
            for sid in selected:
                if pool[sid].get('split') != 'train':
                    raise ValueError('Demonstration records must declare split=train')
                if not isinstance(pool[sid].get('text'), str) or not isinstance(pool[sid].get('triples'), list):
                    raise ValueError('Demonstrations require text and triples')
    return ids

def execute(samples, references, pool, schema, config, manifest, ids, experiment, variants, out, shared_reference=None):
    import hashlib
    os.environ['MCTRA_NLI_MODEL'] = config['nli_model']
    client = None
    rows = []
    shared_reference = Path(shared_reference) if shared_reference else out.parent / 'shared_full_k6'
    cells = [(variant, 6) for variant in variants] if experiment == 'ablation' else [('full', k) for k in (3, 6, 9)]
    source_root = Path(__import__('mctra').__file__).parent
    source_digest = hashlib.sha256(b''.join((p.read_bytes() for p in sorted(source_root.rglob('*.py'))))).hexdigest()
    for variant, k in cells:
        for run in ROUNDS:
            destination = out / variant / f'K{k}' / run
            prediction_file = destination / 'predictions.jsonl'
            if prediction_file.exists():
                raise FileExistsError(f'Refusing to overwrite {prediction_file}')
            destination.mkdir(parents=True, exist_ok=True)
            demo_ids = [str(x) for x in manifest['demonstration_ids'][run][str(k)]]
            demonstrations = [dict(text=pool[x]['text'], triples=pool[x]['triples']) for x in demo_ids]
            payload = [{key: value for key, value in samples[sid].items() if key in {'sample_id', 'text', 'image_path', 'image_paths'}} for sid in ids]
            images = {}
            for sample in payload:
                for filename in sample.get('image_paths', []) or ([sample['image_path']] if sample.get('image_path') else []):
                    images[filename] = hashlib.sha256(Path(filename).read_bytes()).hexdigest()
            metadata = dict(dataset=manifest['dataset'], variant=variant, k=k, run=run, evaluation_ids=ids, demonstration_ids=demo_ids, demonstrations=demonstrations, schema=schema, config=config, source_digest=source_digest, image_digests=images, inputs=payload, unconditional_revisions=1 if variant == 'A2' else None)
            signature = hashlib.sha256(json.dumps(metadata, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            cache = shared_reference / manifest['dataset'] / run / signature if variant == 'full' and k == 6 else None
            predictions, failures = ({}, [])
            if cache and (cache / 'complete.json').exists():
                marker = read_json(cache / 'complete.json')
                raw = (cache / 'predictions.jsonl').read_bytes()
                if marker['signature'] != signature or marker['sha256'] != hashlib.sha256(raw).hexdigest():
                    raise ValueError('Shared reference integrity check failed')
                predictions = read_records(cache / 'predictions.jsonl')
                if set(predictions) != set(ids) or any((r.get('status') == 'failed' for r in predictions.values())):
                    raise ValueError('Shared reference is incomplete')
                prediction_file.write_bytes(raw)
                metadata['shared_reference'] = str(cache)
            else:
                if client is None:
                    client = build_llm_client(dict(base_url=config['base_url'], model=config['model'], api_key=os.environ.get('MCTRA_API_KEY', 'EMPTY'), temperature=0, max_tokens=2048, timeout=config['fixed_method']['timeout_seconds']))
                with prediction_file.open('w', encoding='utf-8') as sink:
                    for sid, sample in zip(ids, payload):
                        agent = MCTRA(client, schema, demonstrations, max_iterations=config['max_iterations'], variant=variant, demonstration_count=k)
                        try:
                            result = agent.run(sample)
                        except Exception as error:
                            result = dict(sample_id=sid, status='failed', error_type=type(error).__name__, error=str(error), triples=[], events=getattr(agent, 'events', []), trajectory=getattr(agent, 'trajectory', []))
                            failures.append(dict(sample_id=sid, error_type=type(error).__name__, error=str(error)))
                        predictions[sid] = result
                        sink.write(json.dumps(result, ensure_ascii=False) + '\n')
                        sink.flush()
                        event_path = destination / 'events' / sid / '_supp' / 'events.jsonl'
                        event_path.parent.mkdir(parents=True, exist_ok=True)
                        event_path.write_text(''.join((json.dumps(e, ensure_ascii=False) + '\n' for e in result['events'])), encoding='utf-8')
                if cache and (not failures):
                    cache.mkdir(parents=True, exist_ok=True)
                    raw = prediction_file.read_bytes()
                    target = cache / 'predictions.jsonl'
                    if target.exists() and target.read_bytes() != raw:
                        raise FileExistsError('Shared reference already contains different predictions')
                    target.write_bytes(raw)
                    (cache / 'complete.json').write_text(json.dumps(dict(signature=signature, sha256=hashlib.sha256(raw).hexdigest()), indent=2), encoding='utf-8')
                    metadata['shared_reference'] = str(cache)
            for sid, result in predictions.items():
                event_path = destination / 'events' / sid / '_supp' / 'events.jsonl'
                if not event_path.exists():
                    event_path.parent.mkdir(parents=True, exist_ok=True)
                    event_path.write_text(''.join((json.dumps(e, ensure_ascii=False) + '\n' for e in result.get('events', []))), encoding='utf-8')
            (destination / 'run.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
            (destination / 'failures.json').write_text(json.dumps(dict(n_failed=len(failures), failures=failures), indent=2), encoding='utf-8')
            if failures:
                rows.append(dict(variant=variant, k=k, run=run, status='incomplete', n_failed=len(failures), micro_f1=None, macro_f1=None))
                continue
            scores = evaluate(predictions, {sid: references[sid] for sid in ids}, matching='source_rules')
            (destination / 'metrics.json').write_text(json.dumps(scores, indent=2), encoding='utf-8')
            rows.append(dict(variant=variant, k=k, run=run, status='complete', n_failed=0, micro_f1=scores['micro']['f1'], macro_f1=scores['macro_f1']))
    summary = []
    for variant, k in cells:
        records = [r for r in rows if r['variant'] == variant and r['k'] == k]
        complete = len(records) == 3 and all((r['status'] == 'complete' for r in records))
        summary.append(dict(variant=variant, k=k, status='complete' if complete else 'incomplete', runs=sum((r['status'] == 'complete' for r in records)), micro_mean=statistics.mean((r['micro_f1'] for r in records)) if complete else None, micro_sd=statistics.stdev((r['micro_f1'] for r in records)) if complete else None, macro_mean=statistics.mean((r['macro_f1'] for r in records)) if complete else None, macro_sd=statistics.stdev((r['macro_f1'] for r in records)) if complete else None))
    for name, records in [('runs.csv', rows), ('summary.csv', summary)]:
        with (out / name).open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    (out / 'summary.json').write_text(json.dumps(dict(scale='0-1', standard_deviation='sample', results=summary), indent=2), encoding='utf-8')
    return summary

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', choices=['ablation', 'k'], required=True)
    parser.add_argument('--dataset', choices=list(COUNTS), required=True)
    parser.add_argument('--samples', type=Path, required=True)
    parser.add_argument('--references', type=Path, required=True)
    parser.add_argument('--demonstrations', type=Path, required=True)
    parser.add_argument('--schema', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--shared-reference', type=Path)
    parser.add_argument('--variants', nargs='+', choices=VARIANTS, default=VARIANTS)
    args = parser.parse_args()
    samples, references = (read_records(args.samples), read_records(args.references))
    records = read_json(args.demonstrations)
    pool = {str(item['sample_id']): item for item in records}
    if len(pool) != len(records):
        raise ValueError('Duplicate demonstration IDs')
    manifest = read_json(args.manifest)
    ids = select_inputs(samples, references, pool, manifest, args.dataset, args.experiment)
    if len(set(args.variants)) != len(args.variants):
        raise ValueError('Duplicate variant')
    if any((not re_safe(sid) for sid in ids)):
        raise ValueError('Sample IDs must be safe directory names')
    args.out.mkdir(parents=True, exist_ok=True)
    execute(samples, references, pool, read_json(args.schema), load_config(args.config), manifest, ids, args.experiment, args.variants, args.out, args.shared_reference)

def re_safe(value):
    import re
    return bool(re.fullmatch('[A-Za-z0-9_.-]+', value)) and value not in {'.', '..'}
if __name__ == '__main__':
    main()
