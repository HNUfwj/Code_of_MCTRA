import argparse
import json
from collections import Counter
from pathlib import Path

def normalize(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Triple fields must be nonempty strings')
    return ' '.join(value.lower().split())

def validate_triples(triples):
    if not isinstance(triples, list):
        raise ValueError('Triples must be an array')
    for triple in triples:
        for field in ('head', 'relation', 'tail'):
            normalize(triple[field])
    return triples

def field_match(left, right, matching):
    left, right = (normalize(left), normalize(right))
    if left == right:
        return True
    if matching == 'exact':
        return False
    return len(set(left) & set(right)) / len(set(left) | set(right)) > 0.8 or left in right or right in left

def relation_key(label, synonyms):
    label = normalize(label)
    return ' '.join(label.rstrip('/').rsplit('/', 1)[-1].split())

def relation_match(left, right, matching, synonyms):
    left, right = (relation_key(left, synonyms), relation_key(right, synonyms))
    if not left or not right:
        return False
    return left == right or (matching == 'source_rules' and (left in right or right in left))

def align(predicted, gold, matching, synonyms):
    remaining = list(range(len(predicted)))
    pairs = []
    for gi, target in enumerate(gold):
        for pi in remaining:
            item = predicted[pi]
            if field_match(item['head'], target['head'], matching) and field_match(item['tail'], target['tail'], matching) and relation_match(item['relation'], target['relation'], matching, synonyms):
                pairs.append((pi, gi))
                remaining.remove(pi)
                break
    return pairs

def scores(tp, fp, fn):
    return {'precision': tp / (tp + fp) if tp + fp else 0.0, 'recall': tp / (tp + fn) if tp + fn else 0.0, 'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0, 'tp': tp, 'fp': fp, 'fn': fn}

def read_records(path):
    records = {}
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            sid = str(record['sample_id'])
            if sid in records:
                raise ValueError(f'Duplicate sample ID: {sid}')
            records[sid] = record
    return records

def evaluate(predictions, references, matching='source_rules', synonyms=None):
    if matching not in {'exact', 'source_rules'}:
        raise ValueError('Unknown matching protocol')
    if set(predictions) != set(references):
        raise ValueError('Prediction and reference sample IDs must agree exactly')
    if any((record.get('status') == 'failed' for record in predictions.values())):
        raise ValueError('Failed samples must be resolved before reporting extraction metrics')
    synonyms = {normalize(k): normalize(v) for k, v in (synonyms or {}).items()}
    counts = {}
    total_tp = total_predicted = total_gold = 0
    for sid, reference in references.items():
        gold = validate_triples(reference['gold_triples'])
        if any((not relation_key(t['relation'], synonyms) for t in gold)):
            raise ValueError(f'Gold relation has an empty terminal label in sample {sid}')
        predicted = validate_triples(predictions[sid]['triples'])
        pairs = align(predicted, gold, matching, synonyms)
        matched_p = {pi for pi, gi in pairs}
        matched_g = {gi for pi, gi in pairs}
        for pi, gi in pairs:
            label = relation_key(gold[gi]['relation'], synonyms)
            counts.setdefault(label, Counter())['tp'] += 1
        for pi, triple in enumerate(predicted):
            if pi not in matched_p:
                label = relation_key(triple['relation'], synonyms)
                counts.setdefault(label, Counter())['fp'] += 1
        for gi, triple in enumerate(gold):
            label = relation_key(triple['relation'], synonyms)
            counts.setdefault(label, Counter())['gold'] += 1
            if gi not in matched_g:
                counts[label]['fn'] += 1
        total_tp += len(pairs)
        total_predicted += len(predicted)
        total_gold += len(gold)
    per_class = {label: scores(c['tp'], c['fp'], c['fn']) for label, c in sorted(counts.items()) if c['gold'] > 0}
    micro = scores(total_tp, total_predicted - total_tp, total_gold - total_tp)
    return {'micro': micro, 'macro_f1': sum((c['f1'] for c in per_class.values())) / len(per_class) if per_class else 0.0, 'per_class': per_class, 'gold_positive_classes': len(per_class), 'samples': len(references), 'matching': matching, 'scale': '0-1'}

def main():
    parser = argparse.ArgumentParser(prog='mctra-evaluate')
    parser.add_argument('--predictions', required=True, type=Path)
    parser.add_argument('--references', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--schema', type=Path)
    parser.add_argument('--matching', choices=['source_rules', 'exact'], default='source_rules')
    args = parser.parse_args()
    protected = {args.predictions.resolve(), args.references.resolve()}
    if args.schema:
        protected.add(args.schema.resolve())
    if args.output.resolve() in protected:
        raise ValueError('Output cannot overwrite an input file')
    schema = json.loads(args.schema.read_text(encoding='utf-8')) if args.schema else {}
    result = evaluate(read_records(args.predictions), read_records(args.references), args.matching, schema.get('synonym_dict', {}))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
if __name__ == '__main__':
    main()
