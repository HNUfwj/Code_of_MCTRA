from __future__ import annotations
import json
import re
from typing import Dict, List, Tuple
import os
_nli_model = None
_nli_tokenizer = None
_nli_failed = False

def get_nli_model(model_name: str='cross-encoder/nli-deberta-v3-base'):
    global _nli_model, _nli_tokenizer, _nli_failed
    if _nli_failed:
        return (None, None)
    if _nli_model is None:
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            _nli_tokenizer = AutoTokenizer.from_pretrained(os.environ.get('MCTRA_NLI_MODEL', model_name))
            _nli_model = AutoModelForSequenceClassification.from_pretrained(os.environ.get('MCTRA_NLI_MODEL', model_name))
            _nli_model.eval()
        except Exception:
            _nli_failed = True
            return (None, None)
    return (_nli_model, _nli_tokenizer)

def nli_predict_batch(premises: List[str], hypotheses: List[str], model_name: str='cross-encoder/nli-deberta-v3-base') -> List[float]:
    model, tokenizer = get_nli_model(model_name)
    if model is None:
        raise RuntimeError('NLI checkpoint is unavailable')
    import torch
    inputs = tokenizer(premises, hypotheses, padding=True, truncation=True, max_length=256, return_tensors='pt')
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=-1)
    entailment_probs = probs[:, 1].tolist()
    return entailment_probs

def _jaccard(a: str, b: str) -> float:
    a_l, b_l = (a.lower(), b.lower())
    if a_l == b_l:
        return 1.0
    sa, sb = (set(a_l), set(b_l))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)
_PRONOUNS = {'he', 'she', 'it', 'they', 'this', 'that', 'these', 'those', 'him', 'her', 'its', 'his', 'who', 'which', 'what'}
_SHORT_VALID = {'us', 'ai', 'uk', 'sd', 'ny', 'dc', 'la', 'sf', 'tv', 'dj', 'bp', 'gm', 'ge', 'hp', 'ib', 'f1', '3d', 'vr', '@', '#', 'ii', 'iv', 'vi'}

def compute_ev(triples, schema):
    if not triples:
        return 1.0

    def mention_score(value):
        value = value.strip()
        lower = value.lower()
        if value.replace(' ', '').isdigit() or all((not ch.isalnum() for ch in value)):
            return 0.3
        if lower in _PRONOUNS or len(value) <= 1 or value.endswith(('...', ',', '.', ';', '-')) or (len(value) > 50):
            return 0.5
        if len(value) <= 2 and (not value.startswith(('@', '#'))) and (lower not in _SHORT_VALID):
            return 0.5
        return 1.0
    scores = []
    for t in triples:
        value = min(mention_score(t.head), mention_score(t.tail))
        if t.head.strip().lower() == t.tail.strip().lower():
            value = 0.3
        entity_types = schema.get('entity_types')
        if entity_types and t.head_type and (t.head_type.upper() not in {x.upper() for x in entity_types}):
            value = min(value, 0.5)
        t.ev_score = value
        scores.append(value)
    return round(sum(scores) / len(scores), 3)

def compute_rv(triples: list, schema: dict) -> float:
    if not triples:
        return 1.0
    relation_types = schema.get('relation_types')
    synonym_dict = schema.get('synonym_dict', {})
    scores = []
    for t in triples:
        rv = 1.0
        rel = t.relation.strip()
        rel_lower = rel.lower()
        if t.head.strip().lower() == t.tail.strip().lower() and len(t.head.strip()) > 0:
            rv = 0.3
        elif len(rel) > 40:
            rv = 0.5
        elif not rel:
            rv = 0.0
        elif relation_types:
            known = [r.lower() for r in relation_types]
            norm_rel = synonym_dict.get(rel_lower, rel_lower)
            if norm_rel in known:
                rv = 1.0
            else:
                substr_match = any((norm_rel in r or r in norm_rel for r in known))
                if substr_match:
                    rv = 0.8
                else:
                    best_jc, best_r = (0.0, '')
                    for r in known:
                        jc = _jaccard(rel_lower, r)
                        if jc > best_jc:
                            best_jc, best_r = (jc, r)
                    if best_jc >= 0.5:
                        rv = 0.9
                    else:
                        rv = 0.0
        else:
            words = rel.split()
            if len(words) > 8:
                rv = 0.7
            elif any((ch in rel for ch in '();,')):
                rv = 0.5
        t.rv_score = round(rv, 3)
        scores.append(rv)
    return round(sum(scores) / len(scores), 3)

def _normalized_text(value):
    import unicodedata
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())

def _mention_in_text(mention, text):
    mention, text = (_normalized_text(mention), _normalized_text(text))
    if not mention:
        return False
    return re.search('(?<!\\w)' + re.escape(mention) + '(?!\\w)', text) is not None

def _entity_mentions(entity, schema):
    aliases = schema.get('entity_aliases', {})
    if not isinstance(aliases, dict):
        raise ValueError('entity_aliases must map canonical names to alias arrays')
    key = _normalized_text(entity)
    forms = [entity]
    for canonical, values in aliases.items():
        if not isinstance(values, list) or any((not isinstance(v, str) or not v.strip() for v in values)):
            raise ValueError('Entity aliases must be nonempty strings in arrays')
        group = [canonical] + values
        if key in {_normalized_text(v) for v in group}:
            forms.extend(group)
    return list(dict.fromkeys((v for v in forms if v.strip())))

def _present_mentions(entity, text, schema):
    return [form for form in _entity_mentions(entity, schema) if _mention_in_text(form, text)]

def _relation_evidence(relation, schema):
    descriptions = schema.get('relation_descriptions', {})
    template = descriptions.get(relation)
    if template is not None:
        if not isinstance(template, str) or '{head}' not in template or '{tail}' not in template:
            raise ValueError('Relation descriptions require {head} and {tail} placeholders')
    phrase = relation.replace('_', ' ').strip()
    return (phrase, template)

def _nli_scores(predict, premises, hypotheses):
    import math
    values = list(predict(premises, hypotheses))
    if len(values) != len(hypotheses):
        raise ValueError('NLI output length must match the input batch')
    if any((isinstance(v, bool) or not isinstance(v, (int, float)) or (not math.isfinite(v)) or (not 0 <= v <= 1) for v in values)):
        raise ValueError('NLI scores must be finite probabilities')
    return values

def compute_es_batch(triples: list, raw_text: str, nli_predict_fn=None, llm_client=None, schema=None) -> float:
    if not triples:
        return 1.0
    schema = schema or {}
    sentences = [s.strip() for s in re.split('[.!?\\n]+', raw_text) if s.strip()]
    pending, hypotheses = ([], [])
    for index, triple in enumerate(triples):
        heads = _present_mentions(triple.head, raw_text, schema)
        tails = _present_mentions(triple.tail, raw_text, schema)
        if not heads or not tails:
            triple.es_score = 0.0
            continue
        phrase, template = _relation_evidence(triple.relation, schema)
        literal = _mention_in_text(triple.head, raw_text) and _mention_in_text(triple.tail, raw_text) and _mention_in_text(phrase, raw_text)
        if literal:
            score = 1.0
            hi = next((i for i, s in enumerate(sentences) if any((_mention_in_text(h, s) for h in heads))), None)
            ti = next((i for i, s in enumerate(sentences) if any((_mention_in_text(v, s) for v in tails))), None)
            if hi is not None and ti is not None:
                distance = abs(hi - ti)
                if distance == 0:
                    score = min(score + 0.05, 1.0)
                elif distance >= 2:
                    score = max(score - 0.1, 0.5)
            triple.es_score = round(score, 3)
        else:
            hypothesis = template.replace('{head}', heads[0]).replace('{tail}', tails[0]) if template else f'{heads[0]} {phrase} {tails[0]}.'
            pending.append(index)
            hypotheses.append(hypothesis)
    if pending:
        values = _nli_scores(nli_predict_fn or nli_predict_batch, [raw_text] * len(pending), hypotheses)
        for index, value in zip(pending, values):
            triples[index].es_score = round(value, 3)
    return round(sum((t.es_score for t in triples)) / len(triples), 3)

def compute_cc_llm(record, llm_client=None, nli_predict_fn=None) -> float:
    if not record.triples or not record.image_description:
        for triple in record.triples:
            triple.cc_score = 1.0
        record.cc_assessment = {'source': 'not_applicable', 'dimensions': {}}
        return 1.0
    if not llm_client:
        return compute_cc_two_level(record, nli_predict_fn)
    from ..prompts import CC_SYSTEM_PROMPT
    payload = {'text': record.raw_text, 'image_description': record.image_description}
    try:
        raw = llm_client.chat(prompt=json.dumps(payload), system=CC_SYSTEM_PROMPT, max_tokens=512, temperature=0)
        raw = re.sub('<think>.*?</think>', '', raw, flags=re.DOTALL).strip()
        if raw.startswith('```'):
            raw = raw.split('\n', 1)[1].rsplit('```', 1)[0]
        data = json.loads(raw)
        dimensions = data['dimensions']
        expected = {'topic', 'entity', 'attribute', 'relation_event'}
        if not isinstance(dimensions, dict) or set(dimensions) != expected:
            raise ValueError('All four CC dimensions are required')
        if any((value not in ('consistent', 'conflict', 'unknown') for value in dimensions.values())):
            raise ValueError('Invalid CC dimension verdict')
        if not isinstance(data.get('reason'), str):
            raise ValueError('CC requires a brief evidence explanation')
        value = 0.3 if 'conflict' in dimensions.values() else 1.0
        record.cc_assessment = {'source': 'model', 'dimensions': dimensions, 'reason': data['reason']}
    except Exception:
        return compute_cc_two_level(record, nli_predict_fn)
    for triple in record.triples:
        triple.cc_score = value
    return value

def compute_cf(triples: list, cc_threshold: float=0.5) -> float:
    if not triples:
        return 1.0
    n = len(triples)
    issues = 0
    cc_conflicts = sum((1 for t in triples if t.cc_score < cc_threshold))
    issues += cc_conflicts
    entity_types = {}
    for t in triples:
        name = t.head.strip().lower()
        if name and t.head_type:
            entity_types.setdefault(name, set()).add(t.head_type.upper())
    type_conflicts = sum((1 for types in entity_types.values() if len(types) > 1))
    issues += type_conflicts
    seen = set()
    duplicates = 0
    for t in triples:
        key = (t.head.lower().strip(), t.relation.lower().strip(), t.tail.lower().strip())
        if key in seen:
            duplicates += 1
        seen.add(key)
    issues += duplicates
    contradictions = 0
    rel_pairs = set()
    for t in triples:
        h = t.head.lower().strip()
        r = t.relation.lower().strip()
        tail = t.tail.lower().strip()
        if h and tail and (h != tail):
            reverse = (tail, r, h)
            if reverse in rel_pairs:
                contradictions += 1
            rel_pairs.add((h, r, tail))
    issues += contradictions
    issues = min(issues, n)
    return round(1.0 - issues / n, 3)


def classify_triples(record) -> Tuple[list, list, dict]:
    if not record.schema.get('reliability_guidance', True):
        return ([], list(record.triples), {t.tid: ['Check source support and relation direction'] for t in record.triples})
    disabled = set(record.schema.get('disabled_dimensions', []))
    confirmed = []
    problems = []
    reasons: Dict[int, list] = {}
    for t in record.triples:
        ev_perfect = 'EV' in disabled or t.ev_score >= 1.0
        rv_perfect = 'RV' in disabled or t.rv_score >= 1.0
        es_strong = 'ES' in disabled or t.es_score >= 0.95
        cc_clean = 'CC' in disabled or t.cc_score >= 0.75
        if ev_perfect and rv_perfect and es_strong and cc_clean:
            confirmed.append(t)
        else:
            problems.append(t)
            r = []
            if not ev_perfect:
                r.append(f'entity validity imperfect (EV={t.ev_score})')
            if not rv_perfect:
                r.append(f'relation match imperfect (RV={t.rv_score})')
            if not es_strong:
                r.append(f'evidence not strong enough (ES={t.es_score})')
            if not cc_clean:
                r.append(f'cross-modal conflict possible (CC={t.cc_score})')
            reasons[t.tid] = r
    return (confirmed, problems, reasons)

def compute_cc_two_level(record, nli_predict_fn=None, threshold=0.5):
    if not record.image_description:
        value = 1.0
    else:
        predict = nli_predict_fn or nli_predict_batch
        probability = _nli_scores(predict, [record.raw_text], [record.image_description])[0]
        value = 1.0 if probability >= threshold else 0.3
    record.cc_assessment = {'source': 'nli_fallback', 'dimensions': {}, 'entailment_probability': probability} if record.image_description else {'source': 'not_applicable', 'dimensions': {}}
    for triple in record.triples:
        triple.cc_score = value
    return value

def auto_quality_audit(record, nli_predict_fn=None, llm_client=None, disabled=None):
    disabled = set(disabled or [])
    ev = compute_ev(record.triples, record.schema) if 'EV' not in disabled else 1.0
    rv = compute_rv(record.triples, record.schema) if 'RV' not in disabled else 1.0
    es = compute_es_batch(record.triples, record.raw_text, nli_predict_fn, llm_client, schema=record.schema) if 'ES' not in disabled else 1.0
    has_image = bool(record.image_description)
    cc = (compute_cc_llm(record, llm_client, nli_predict_fn) if has_image and llm_client else compute_cc_two_level(record, nli_predict_fn)) if 'CC' not in disabled else 1.0
    for t in record.triples:
        for name in disabled & {'EV', 'RV', 'ES', 'CC'}:
            setattr(t, name.lower() + '_score', 1.0)
    record.conflict_detected = cc < 0.5
    cf = compute_cf(record.triples) if has_image and 'CF' not in disabled else 1.0
    import math
    values = dict(EV=ev, RV=rv, ES=es, CC=cc, CF=cf)
    names = set(values) if has_image else {'EV', 'RV', 'ES'}
    active = [values[n] for n in sorted(names - disabled)]
    composite = round(math.prod(active) ** (1 / len(active)), 3)
    record.vg_dtr = dict(EV=ev, RV=rv, CC=cc, ES=es, CF=cf, composite=composite)
    for t in record.triples:
        tags = []
        if 'EV' not in disabled and t.ev_score < 0.8:
            tags.append('type_violation')
        if 'RV' not in disabled and t.rv_score < 0.9:
            tags.append('relation_legality')
        if not disabled & {'ES', 'CC'} and 0.6 <= t.es_score < 0.8 and (cc >= 0.5):
            tags.append('suspect_hallucination')
        if not disabled & {'ES', 'CC'} and cc < 0.5:
            tags.append('cross_modal_conflict' if t.es_score > 0.8 else 'filter')
        t.status_tag = ';'.join(tags)
    return json.dumps(record.vg_dtr)
