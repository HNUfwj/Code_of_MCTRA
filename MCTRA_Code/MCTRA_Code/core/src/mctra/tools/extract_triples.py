from __future__ import annotations
from dataclasses import asdict
import json
import re
from ..schema import AgentRecord
from ..tool_base import Observation

def _parse_llm_triples(raw):
    from ..output_validation import parse_triple_list
    return parse_triple_list(raw)

def _build_initial_prompt(record: AgentRecord) -> str:
    from ..shared_extraction_prompt import build_extraction_prompt
    schema = record.schema
    text = record.raw_text[:4000]
    img_desc = '' if record.conflict_detected else record.image_description or ''
    entity_types = schema.get('entity_types') or ['PER', 'ORG', 'LOC', 'MISC']
    relation_types = schema.get('relation_types') or []
    synonym_dict = schema.get('synonym_dict', {})
    few_shot = schema.get('few_shot', [])
    prompt = build_extraction_prompt(text=text, entity_types=entity_types, relation_types=relation_types, synonym_dict=synonym_dict, img_desc=img_desc if img_desc else None, few_shot=few_shot if few_shot else None)
    return prompt

def _build_revise_prompt(record: AgentRecord, confirmed: list, problems: list, reasons: dict, revise_hints: str, revise_mode: str=None, state_memory: str='') -> str:
    problem_lines = []
    for t in problems:
        disabled = set(record.schema.get('disabled_dimensions', []))
        scores = ' '.join((f"{n}={getattr(t, n.lower() + '_score')}" for n in ('EV', 'RV', 'ES', 'CC') if n not in disabled)) if record.schema.get('reliability_guidance', True) else ''
        issues = reasons.get(t.tid, [])
        fix = _build_specific_fixes([t], reasons, record.raw_text)
        problem_lines.append(f"  tid={t.tid}: ({t.head} -{t.relation}-> {t.tail}) [{scores}]\n    Issues: {', '.join(issues)}\n    Fix: {fix}")
    problems_text = '\n'.join(problem_lines) if problem_lines else 'No problem candidate'
    text = record.raw_text[:3000]
    prompt = f'You are performing a PATCH revision. Do NOT re-output all triples.\nOnly output the changes needed for the PROBLEM triples listed below.\n\n[Problem triples to fix]:\n{problems_text}\n\n[Context]:\n{revise_hints}\n\nText:\n{text}\n\nOutput ONLY a JSON object with the patch:\n{{\n  "delete": [tid1, tid2, ...],\n  "modify": [{{"tid": 1, "head": "new_name", "relation": "new_rel", "tail": "new_tail"}}],\n  "add": [{{"parent_tid": 1, "head": "...", "relation": "...", "tail": "...", "head_type": "..."}}]\n}}\n\nRules:\n- delete: tids of triples to REMOVE (hallucinations, self-relations, unsupported)\n- modify: tids to FIX with new values (only include changed fields)\n- add: entirely new triples found in text but missing from extraction\n- If no changes needed for a category, use empty array []\n- Output ONLY the JSON object, no explanation\n'
    context = dict(schema={k: v for k, v in record.schema.items() if k not in {'disabled_dimensions', 'reliability_guidance'}}, image_description=record.image_description, investigation=record.conflict_report, quality={k: v for k, v in record.vg_dtr.items() if k not in record.schema.get('disabled_dimensions', [])}, protected=[{k: v for k, v in asdict(t).items() if k not in {d.lower() + '_score' for d in record.schema.get('disabled_dimensions', [])}} for t in confirmed])
    return prompt + '\nRevision context:\n' + json.dumps(context, ensure_ascii=False)

def _extract_initial(agent, revise_hints):
    record = agent._record
    record.extract_call_count += 1
    prompt = _build_initial_prompt(record)
    system = f"Extract only source-supported schema-constrained relation triples. Use the {len(record.schema['few_shot'])} supplied demonstrations. Return only a JSON array without explanation."
    for attempt in range(2):
        instruction = system if attempt == 0 else system + ' The previous response was invalid. Correct only the JSON format while retaining the same evidence requirements.'
        try:
            raw = agent.llm_client.chat(prompt=prompt, system=instruction, max_tokens=2048, temperature=0)
        except Exception as error:
            return Observation(success=False, summary=f'Model call failed: {error}')
        triples = _parse_llm_triples(raw)
        if triples is None:
            continue
        for item in triples:
            record.add_triple(item['head'], item['relation'], item['tail'], item.get('head_type', ''))
        return Observation(success=True, data=dict(triples=[asdict(t) for t in record.triples], format_attempts=attempt + 1), summary=f'Extracted {len(triples)} triples')
    return Observation(success=False, summary='Invalid triple output after format retry')

def _parse_patch(raw):
    cleaned = raw.strip()
    if cleaned.startswith('```'):
        cleaned = cleaned.split('\n', 1)[1].rsplit('```', 1)[0].strip()
    data = json.loads(cleaned)
    if not isinstance(data, dict) or set(data) != {'delete', 'modify', 'add'}:
        raise ValueError('Patch requires exactly delete, modify, and add')
    if any((not isinstance(data[key], list) for key in data)):
        raise ValueError('Every patch field must be an array')
    return data

def _build_specific_fixes(problems, reasons, raw_text):
    return '\n'.join((f'tid={t.tid}: ' + '; '.join(reasons.get(t.tid, [])) for t in problems))
from ..prompts import MODE_INSTRUCTIONS
from .semantic_scorer import classify_triples

def _extract_revise(agent, revise_hints, target_ids=None):
    record = agent._record
    if not record.triples:
        return Observation(success=True, data=dict(triples=[], patch=dict(delete=[], modify=[], add=[]), mode='autonomous', targets=[], prompt='', confirmed=[]), summary='Empty candidate set; no update required')
    confirmed, candidates, reasons = classify_triples(record)
    match = re.search('mode=(\\w+)', revise_hints)
    mode = match.group(1) if match else 'autonomous'
    disabled = set(record.schema.get('disabled_dimensions', []))
    if mode == 'precision' and 'ES' in disabled or (mode == 'normalization' and 'EV' in disabled):
        raise ValueError('Revision mode requires an active assessment dimension')
    if mode not in MODE_INSTRUCTIONS:
        raise ValueError('Unknown revision mode')
    eligible = {t.tid for t in candidates}
    if target_ids is None:
        if mode == 'precision':
            target_ids = [t.tid for t in candidates if t.es_score < 0.6]
        elif mode == 'normalization':
            target_ids = [t.tid for t in candidates if t.ev_score < 0.5]
        elif mode == 'unconditional':
            target_ids = [t.tid for t in candidates]
        else:
            raise ValueError('Autonomous revision requires explicit target IDs')
    if not isinstance(target_ids, list) or any((type(tid) is not int for tid in target_ids)):
        raise ValueError('Target IDs must be an integer array')
    allowed = set(target_ids)
    if not allowed or not allowed <= eligible:
        raise ValueError('Targets must be nonempty, current, and unprotected')
    if mode == 'precision' and any((t.es_score >= 0.6 for t in candidates if t.tid in allowed)):
        raise ValueError('Mandatory precision targets must have ES below 0.6')
    if mode == 'normalization' and any((t.ev_score >= 0.5 for t in candidates if t.tid in allowed)):
        raise ValueError('Mandatory normalization targets must have EV below 0.5')
    problems = [t for t in candidates if t.tid in allowed]
    prompt = _build_revise_prompt(record, confirmed, problems, reasons, revise_hints, revise_mode=mode)
    prompt += '\nMode instructions: ' + MODE_INSTRUCTIONS[mode]
    prompt += '\nAllowed target IDs: ' + json.dumps(sorted(allowed))
    prompt += '\nEvery add item must include parent_tid referring to an allowed target. Return exactly delete, modify, add arrays.'
    raw = agent.llm_client.chat(prompt, system='Return only a valid JSON patch. No explanation. No edits outside the authorized targets.', max_tokens=2048, temperature=0)
    patch = _parse_patch(raw)
    deletions, modifications, additions = (patch['delete'], patch['modify'], patch['add'])
    if any((type(tid) is not int or tid not in allowed for tid in deletions)):
        raise ValueError('Invalid deletion target')
    touched = set(deletions)
    if len(touched) != len(deletions):
        raise ValueError('Duplicate deletion target')
    fields = {'head', 'relation', 'tail', 'head_type'}
    for item in modifications:
        if not isinstance(item, dict) or type(item.get('tid')) is not int or item['tid'] not in allowed:
            raise ValueError('Invalid modification target')
        tid = item['tid']
        if tid in touched or not set(item) - {'tid'} or (not set(item) <= fields | {'tid'}):
            raise ValueError('Conflicting or empty modification')
        touched.add(tid)
        if any((not isinstance(v, str) or not v.strip() for k, v in item.items() if k != 'tid')):
            raise ValueError('Modified fields must be nonempty strings')
        if 'relation' in item and item['relation'].strip() not in record.schema['relation_types']:
            raise ValueError('Relation outside schema')
    for item in additions:
        if not isinstance(item, dict) or type(item.get('parent_tid')) is not int or item['parent_tid'] not in allowed:
            raise ValueError('Addition must refer to an authorized target')
        if not set(item) <= fields | {'parent_tid'}:
            raise ValueError('Unexpected addition field')
        if any((not isinstance(item.get(k), str) or not item[k].strip() for k in ('head', 'relation', 'tail'))):
            raise ValueError('Incomplete addition')
        if 'head_type' in item and (not isinstance(item['head_type'], str)):
            raise ValueError('Invalid entity type')
        if item['relation'].strip() not in record.schema['relation_types']:
            raise ValueError('Relation outside schema')
    from copy import deepcopy
    revised = deepcopy(record.triples)
    by_id = {t.tid: t for t in revised}
    for item in modifications:
        for key in fields & item.keys():
            setattr(by_id[item['tid']], key, item[key].strip())
    record.triples = [t for t in revised if t.tid not in deletions]
    for item in additions:
        record.add_triple(item['head'].strip(), item['relation'].strip(), item['tail'].strip(), item.get('head_type', '').strip())
    record.extract_call_count += 1
    return Observation(success=True, data={'triples': [asdict(t) for t in record.triples], 'patch': patch, 'mode': mode, 'targets': sorted(allowed), 'prompt': prompt, 'confirmed': [t.tid for t in confirmed], 'relation_schema': record.schema['relation_types']}, summary='Targeted incremental patch applied')
