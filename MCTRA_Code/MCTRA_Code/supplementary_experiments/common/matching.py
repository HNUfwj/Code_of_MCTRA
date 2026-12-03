from mctra.metrics import align, relation_key, validate_triples

def greedy_align(predicted, gold):
    validate_triples(predicted)
    validate_triples(gold)
    if any((not relation_key(t['relation'], {}) for t in gold)):
        raise ValueError('Gold relation has an empty terminal label')
    pairs = align(predicted, gold, 'source_rules', {})
    tp = len(pairs)
    fp, fn = (len(predicted) - tp, len(gold) - tp)
    return dict(exact_tp=tp, fp=fp, fn=fn, matched_pairs=pairs, f1=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0)
