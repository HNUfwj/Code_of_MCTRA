import os
import sys
import json
import glob
import re
import csv
import time
import argparse
import collections
import numpy as np
from concurrent.futures import ThreadPoolExecutor, as_completed
sys.path.insert(0, '/root/autodl-tmp')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.data_io import load_config, load_gold, HERE
from mctra.tools.extract_triples import _parse_patch
from common.matching import greedy_align
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
BASE_URL_DEFAULT = 'http://127.0.0.1:8000/v1'
DS_PREFIX = [('mre-mi_', 'MRE-MI'), ('jmere_', 'JMERE'), ('mnre_', 'MNRE')]
PATCH_SYS = 'You are a revision expert. Output ONLY a JSON patch object with keys: delete (array of tids), modify (array of {tid, ...}), add (array of {head, relation, tail}). No explanation.'
FULL_SYS = 'You are a revision expert. Output ONLY a JSON array of the complete revised triple set. No explanation.'
CTX_RE = re.compile('((?:【Context】|\\[Context\\]):\\s*\\n)(.*?)(\\n\\nText:)', re.DOTALL)
OUT_MARK = '\n\nOutput ONLY a JSON object with the patch:'
UNIFORM_B = 'Review the problem triples using the source text evidence, reliability assessments (EV/RV/ES/CC), and diagnostic feedback below. Delete or revise unsupported or invalid content, retain supported content, and return edits strictly in the specified delete/modify/add format.'
C_HEADER = 'You are performing a FULL revision. Fix the PROBLEM triples listed below, then output the COMPLETE revised set of all triples that should remain.\n\n'
C_OUT = 'Output ONLY a JSON array of the COMPLETE revised triple set (include every triple that should remain, both unchanged and fixed):\n[\n  {"tid": 0, "head": "...", "relation": "...", "tail": "...", "head_type": "..."}\n]\n\nRules:\n- Include ALL triples that should remain in the final set (unchanged and fixed ones).\n- For fixed triples, output their final head/relation/tail values (you may reuse the original tid).\n- Do NOT output an edit list (no delete/modify/add keys).\n- Do NOT include any explanation; output only the JSON array.\n- If the final set is empty, output: []\n'

def detect_ds(sid):
    for p, name in DS_PREFIX:
        if sid.startswith(p):
            return name
    return None

def classify_family(e):
    if not e.get('forced'):
        return 'autonomous'
    reason = e.get('force_reason') or ''
    if 'CC' in reason and 'ES<' in reason:
        return 'CC-ES'
    if 'EV<' in reason:
        return 'EV'
    if 'ES<' in reason:
        return 'ES'
    return 'forced-other'

def norm(t):
    return {'head': str(t.get('head', '')).strip(), 'relation': str(t.get('relation', '')).strip(), 'tail': str(t.get('tail', '')).strip()}

def key3(t):
    return (str(t.get('head', '')).strip(), str(t.get('relation', '')).strip(), str(t.get('tail', '')).strip())

def fmt_tid_line(t):
    return f"  tid={t.get('tid')}: ({t.get('head')} -{t.get('relation')}-> {t.get('tail')}) [EV={t.get('ev', t.get('ev_score', '?'))} RV={t.get('rv', t.get('rv_score', '?'))} ES={t.get('es', t.get('es_score', '?'))} CC={t.get('cc', t.get('cc_score', '?'))}]"

def full_set_block(s_before):
    lines = ['【Current full triple set】(all current triples; retain those that remain valid):']
    for t in s_before:
        lines.append(fmt_tid_line(t))
    return '\n'.join(lines)

def build_armA(prompt, s_before):
    return prompt

def mode_guidance(prompt):
    if '\nMode instructions:' not in prompt:
        return ''
    text = prompt.split('\nMode instructions:', 1)[1]
    return re.split('\\nAllowed target IDs:|\\nEvery add item', text, maxsplit=1)[0].strip()

def build_armB(prompt, s_before):
    result, count = CTX_RE.subn(lambda m: m.group(1) + UNIFORM_B + m.group(3), prompt, count=1)
    if count != 1:
        raise ValueError('Missing or ambiguous revision context')
    result = re.sub('(\\nMode instructions:).*?(?=\\nAllowed target IDs:|\\nEvery add item|\\Z)', lambda m: m.group(1) + ' ' + UNIFORM_B, result, flags=re.DOTALL)
    return result

def build_armC(prompt, s_before):
    pre_out = prompt.split(OUT_MARK, 1)[0]
    positions = [pre_out.find(marker) for marker in ['[Problem triples to fix]', '【Problem triples to fix】']]
    idx = min([i for i in positions if i >= 0], default=0)
    body = pre_out[idx:]
    context = prompt.split('\nRevision context:\n', 1)[1].split('\nMode instructions:', 1)[0] if '\nRevision context:\n' in prompt else ''
    guidance = mode_guidance(prompt)
    guidance = ' '.join((sentence.strip() for sentence in re.split('(?<=[.!?])\\s+', guidance) if not sentence.lower().startswith(('do not regenerate', 'return only', 'output only'))))
    return C_HEADER + full_set_block(s_before) + '\n\n' + body + '\nRevision context:\n' + context + ('\nMode instructions: ' + guidance if guidance else '') + '\n\n' + C_OUT

def validate_relations(items, relation_schema):
    if not isinstance(relation_schema, list) or not relation_schema:
        raise ValueError('An explicit relation schema is required')
    allowed = set(relation_schema)
    for item in items:
        if 'relation' in item and (not isinstance(item['relation'], str) or item['relation'].strip() not in allowed):
            raise ValueError('Relation outside schema')

def extract_relation_schema(prompt):
    marker = '\nRevision context:\n'
    if marker not in prompt:
        return None
    value, _ = json.JSONDecoder().raw_decode(prompt.split(marker, 1)[1].lstrip())
    return value.get('schema', {}).get('relation_types')

def apply_incremental(s_before, confirmed_tids, patch, target_tids=None, relation_schema=None):
    if not s_before:
        return []
    validate_relations(patch['modify'] + patch['add'], relation_schema)
    from copy import deepcopy
    allowed = set(target_tids) if target_tids is not None else {t['tid'] for t in s_before} - set(confirmed_tids)
    protected = set(confirmed_tids)
    current = {t['tid']: deepcopy(t) for t in s_before}
    if not allowed <= current.keys() or allowed & protected:
        raise ValueError('Invalid or protected edit targets')
    touched = set()
    for tid in patch['delete']:
        if type(tid) is not int or tid not in allowed or tid in touched:
            raise ValueError('Invalid deletion')
        touched.add(tid)
        del current[tid]
    fields = {'head', 'relation', 'tail', 'head_type'}
    for item in patch['modify']:
        tid = item.get('tid')
        if type(tid) is not int or tid not in allowed or tid in touched or (not set(item) <= fields | {'tid'}) or (not set(item) - {'tid'}):
            raise ValueError('Invalid modification')
        touched.add(tid)
        for key in set(item) - {'tid'}:
            if not isinstance(item[key], str) or not item[key].strip():
                raise ValueError('Empty modification field')
            current[tid][key] = item[key].strip()
    tris = list(current.values())
    next_id = max([t['tid'] for t in s_before] + [-1]) + 1
    for item in patch['add']:
        if type(item.get('parent_tid')) is not int or item['parent_tid'] not in allowed:
            raise ValueError('Addition requires an authorized parent')
        if not set(item) <= fields | {'parent_tid'} or any((not isinstance(item.get(k), str) or not item[k].strip() for k in ('head', 'relation', 'tail'))):
            raise ValueError('Invalid addition')
        if 'head_type' in item and (not isinstance(item['head_type'], str)):
            raise ValueError('Invalid entity type')
        tris.append(dict(tid=next_id, head=item['head'].strip(), relation=item['relation'].strip(), tail=item['tail'].strip(), head_type=item.get('head_type', '').strip()))
        next_id += 1
    return tris

def parse_full_set(raw):
    from mctra.output_validation import parse_triple_list
    return parse_triple_list(raw, allow_tid=True)

def apply_full(s_before, confirmed_tids, out_set, relation_schema=None):
    from mctra.output_validation import validate_triple_list
    out_set = validate_triple_list(out_set, allow_tid=True)
    validate_relations(out_set, relation_schema)
    result = [{'tid': i, 'head': t['head'], 'relation': t['relation'], 'tail': t['tail'], 'head_type': t.get('head_type', '')} for i, t in enumerate(out_set)]
    present = {key3(t) for t in result}
    conf = set((int(c) for c in confirmed_tids or []))
    restored = 0
    for ct in s_before:
        if ct.get('tid') in conf and key3(ct) not in present:
            result.append({'tid': -(1000 + restored), 'head': ct.get('head', ''), 'relation': ct.get('relation', ''), 'tail': ct.get('tail', ''), 'head_type': ct.get('head_type', '')})
            present.add(key3(ct))
            restored += 1
    return (result, restored)

def make_client(base_url):
    from openai import OpenAI
    return OpenAI(base_url=base_url, api_key='EMPTY', timeout=240)

def gen_once(client, model, prompt, system, max_tokens, retries=0):
    last = None
    for _ in range(retries + 1):
        t0 = time.time()
        try:
            resp = client.chat.completions.create(model=model, messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}], temperature=0, max_tokens=max_tokens)
            dt = time.time() - t0
            ch = resp.choices[0]
            u = getattr(resp, 'usage', None)
            return {'ok': True, 'raw': ch.message.content or '', 'finish': getattr(ch, 'finish_reason', None), 'latency': round(dt, 3), 'usage': {'prompt_tokens': getattr(u, 'prompt_tokens', None), 'completion_tokens': getattr(u, 'completion_tokens', None), 'total_tokens': getattr(u, 'total_tokens', None)} if u else None}
        except Exception as e:
            last = str(e)
            time.sleep(0.5)
    return {'ok': False, 'raw': '', 'finish': None, 'latency': None, 'usage': None, 'error': last}

def collect_events(glob_pat, families=None):
    cases = []
    for f in sorted(glob.glob(glob_pat)):
        sd = os.path.dirname(os.path.dirname(f))
        rev_idx = 0
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            try:
                e = json.loads(line)
            except Exception:
                continue
            if e.get('event') != 'revise':
                continue
            sid = e.get('sample_id')
            ds = detect_ds(sid) if sid else None
            if ds is None:
                continue
            fam = classify_family(e)
            this_idx = rev_idx
            rev_idx += 1
            if families and fam not in families:
                continue
            s_before = e.get('s_before')
            prompt = e.get('revise_prompt')
            if not s_before or not prompt:
                continue
            cases.append({'event_id': f'{ds}:{sid}:r{this_idx}', 'sample_id': sid, 'dataset': ds, 'family': fam, 'sd': sd, 's_before': s_before, 'stored_prompt': prompt, 'stored_patch': e.get('revise_patch') or {}, 'relation_schema': e.get('relation_schema'), 'P_problem_tids': [int(x) for x in e.get('P_problem_tids') or []], 'C_confirmed_tids': [int(x) for x in e.get('C_confirmed_tids') or []], 's_after_tool_stored': e.get('s_after_tool')})
    return cases

def is_gold(t, gold):
    if not gold:
        return False
    r = greedy_align([norm(t)], gold)
    return r.get('exact_tp', 0) > 0

def eval_arm(state, gold):
    r = greedy_align([norm(t) for t in state], gold)
    return {'tp': int(r['exact_tp']), 'fp': int(r['fp']), 'fn': int(r['fn']), 'n_pred': len(state), 'f1': round(2 * r['exact_tp'] / (2 * r['exact_tp'] + r['fp'] + r['fn']), 4) if 2 * r['exact_tp'] + r['fp'] + r['fn'] > 0 else 0.0}

def non_target_stats(s_before, problem_tids, confirmed_tids, state_after, gold):
    after_keys = {key3(t) for t in state_after}
    pset = set(problem_tids)
    cset = set(confirmed_tids)
    U = [t for t in s_before if t.get('tid') not in pset and is_gold(t, gold)]
    U_lost = sum((1 for t in U if key3(t) not in after_keys))
    Cc = [t for t in s_before if t.get('tid') in cset and is_gold(t, gold)]
    Cc_lost = sum((1 for t in Cc if key3(t) not in after_keys))
    return {'U': len(U), 'U_lost': U_lost, 'Cc': len(Cc), 'Cc_lost': Cc_lost}

def micro_f1(records, arm):
    tp = sum((r[arm]['tp'] for r in records))
    fp = sum((r[arm]['fp'] for r in records))
    fn = sum((r[arm]['fn'] for r in records))
    den = 2 * tp + fp + fn
    return (round(2 * tp / den, 4) if den else 0.0, tp, fp, fn)

def pooled_before(records):
    tp = sum((r['before']['tp'] for r in records))
    fp = sum((r['before']['fp'] for r in records))
    fn = sum((r['before']['fn'] for r in records))
    den = 2 * tp + fp + fn
    return (round(2 * tp / den, 4) if den else 0.0, tp, fp, fn)

def rate(records, arm, field_num, field_den):
    num = sum((r[arm][field_num] for r in records))
    den = sum((r[arm][field_den] for r in records))
    return (round(num / den, 4) if den else None, num, den)

def aggregate(records):
    if not records:
        return None
    res = {'n_events': len(records), 'n_samples': len({r['sample_id'] for r in records}), 'before_micro_f1': pooled_before(records)[0]}
    for arm in ('A', 'B', 'C'):
        f1, tp, fp, fn = micro_f1(records, arm)
        nl, nl_n, nl_d = rate(records, arm, 'U_lost', 'U')
        cl, cl_n, cl_d = rate(records, arm, 'Cc_lost', 'Cc')
        res[arm] = {'micro_f1': f1, 'tp': tp, 'fp': fp, 'fn': fn, 'delta_tp': tp - pooled_before(records)[1], 'delta_fp': fp - pooled_before(records)[2], 'nontarget_loss': nl, 'nontarget_loss_den': nl_d, 'confirmed_loss': cl, 'confirmed_loss_den': cl_d}
    nlA = rate(records, 'A', 'U_lost', 'U')[0]
    nlB = rate(records, 'B', 'U_lost', 'U')[0]
    nlC = rate(records, 'C', 'U_lost', 'U')[0]
    mtA = mean_tokens(records, 'A')
    mtB = mean_tokens(records, 'B')
    mtC = mean_tokens(records, 'C')
    res['paired'] = {'A_minus_B_micro_f1': round(res['A']['micro_f1'] - res['B']['micro_f1'], 4), 'A_minus_C_micro_f1': round(res['A']['micro_f1'] - res['C']['micro_f1'], 4), 'A_minus_B_nontarget_loss': round(nlA - nlB, 4) if None not in (nlA, nlB) else None, 'A_minus_C_nontarget_loss': round(nlA - nlC, 4) if None not in (nlA, nlC) else None, 'A_minus_B_out_tokens': round(mtA - mtB, 2) if None not in (mtA, mtB) else None, 'A_minus_C_out_tokens': round(mtA - mtC, 2) if None not in (mtA, mtC) else None}
    return res

def mean_tokens(records, arm):
    v = [r[arm]['out_tokens'] for r in records if r[arm]['out_tokens'] is not None]
    return float(np.mean(v)) if v else None

def efficiency(records, arm):
    out = [(r[arm]['out_tokens'], r[arm]['in_tokens'], r[arm]['total_tokens'], r[arm]['latency']) for r in records]

    def stat(idx):
        v = [x[idx] for x in out if x[idx] is not None]
        if not v:
            return {'mean': None, 'median': None}
        return {'mean': round(float(np.mean(v)), 2), 'median': round(float(np.median(v)), 2)}
    n = len(records)
    n_parsefail = sum((1 for r in records if not r[arm]['parse_ok']))
    n_trunc = sum((1 for r in records if r[arm]['truncated']))
    n_apifail = sum((1 for r in records if not r[arm]['api_ok']))
    return {'n': n, 'in_tokens': stat(1), 'out_tokens': stat(0), 'total_tokens': stat(2), 'latency': stat(3), 'parse_fail_rate': round(n_parsefail / n, 4) if n else None, 'truncation_rate': round(n_trunc / n, 4) if n else None, 'api_fail_rate': round(n_apifail / n, 4) if n else None}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glob', default=os.path.join(HERE, 'rerun', '*', '*', '*', '_supp', 'events.jsonl'))
    ap.add_argument('--schemas', help='JSON mapping dataset names to relation label arrays')
    ap.add_argument('--workers', type=int, default=32)
    ap.add_argument('--families', default='', help='Comma-separated families: autonomous,EV,ES,CC-ES; empty selects all')
    ap.add_argument('--limit', type=int, default=0, help='Process the first N events; zero selects all')
    ap.add_argument('--dry', action='store_true', help='Build and validate prompts without generation')
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--model', required=True)
    ap.add_argument('--base_url', default=BASE_URL_DEFAULT)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(OUT, 'prompt_diff'), exist_ok=True)
    families = set((f.strip() for f in args.families.split(',') if f.strip())) or None
    cfg = load_config()
    cases = collect_events(args.glob, families)
    if args.limit:
        cases = cases[:args.limit]
    schemas = json.load(open(args.schemas, encoding='utf-8')) if args.schemas else {}
    for c in cases:
        c['relation_schema'] = schemas.get(c['dataset']) or c.get('relation_schema') or extract_relation_schema(c['stored_prompt'])
        validate_relations([], c['relation_schema'])
        c['prompts'] = {'A': (build_armA(c['stored_prompt'], c['s_before']), PATCH_SYS, 1024), 'B': (build_armB(c['stored_prompt'], c['s_before']), PATCH_SYS, 1024), 'C': (build_armC(c['stored_prompt'], c['s_before']), FULL_SYS, 2048)}
    fam_counts = collections.Counter((c['family'] for c in cases))
    if args.dry:
        for c in cases[:args.limit or 3]:
            for arm in ('A', 'B', 'C'):
                p = c['prompts'][arm][0]
                assert '[Problem triples to fix]' in p or '【Problem triples to fix】' in p, (c['event_id'], arm)
            assert CTX_RE.search(c['prompts']['A'][0])
            assert UNIFORM_B in c['prompts']['B'][0]
            assert 'COMPLETE revised triple set' in c['prompts']['C'][0]
        for c in cases[:min(len(cases), 50)]:
            d = os.path.join(OUT, 'prompt_diff', c['event_id'].replace(':', '_') + '.txt')
            with open(d, 'w') as f:
                for arm in ('A', 'B', 'C'):
                    f.write(f'================ ARM {arm} ================\n')
                    f.write(c['prompts'][arm][0])
                    f.write('\n\n')
        return
    client = make_client(args.base_url)
    tasks = []
    for ci, c in enumerate(cases):
        for arm in ('A', 'B', 'C'):
            prompt, system, mt = c['prompts'][arm]
            tasks.append((ci, arm, prompt, system, mt))
    results = [dict() for _ in cases]
    t_start = time.time()
    done = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(gen_once, client, args.model, p, s, mt): (ci, arm) for ci, arm, p, s, mt in tasks}
        for fut in as_completed(futs):
            ci, arm = futs[fut]
            results[ci][arm] = fut.result()
            done += 1
            if done % 60 == 0:
                pass
    golds = {}

    def gold_for(ds):
        if ds not in golds:
            dc = cfg['datasets'][ds]
            golds[ds] = load_gold(dc['dataset'], dc['data_dir'])
        return golds[ds]
    raw_out = open(os.path.join(OUT, 'raw_outputs.jsonl'), 'w')
    rep_out = open(os.path.join(OUT, 'replay_results.jsonl'), 'w')
    records = []
    failures = []
    for ci, c in enumerate(cases):
        gold = gold_for(c['dataset']).get(c['sample_id'], [])
        s_before = c['s_before']
        before_eval = eval_arm(s_before, gold)
        rec = {'event_id': c['event_id'], 'sample_id': c['sample_id'], 'dataset': c['dataset'], 'family': c['family'], 'n_before': len(s_before), 'n_problem': len(c['P_problem_tids']), 'n_confirmed': len(c['C_confirmed_tids']), 'before': before_eval}
        arm_after = {}
        for arm in ('A', 'B', 'C'):
            g = results[ci].get(arm) or {'ok': False, 'raw': '', 'finish': None, 'usage': None, 'latency': None, 'error': 'missing'}
            raw = g.get('raw', '')
            finish = g.get('finish')
            u = g.get('usage') or {}
            api_ok = bool(g.get('ok'))
            if arm in ('A', 'B'):
                try:
                    if not api_ok:
                        raise ValueError('Generation failed')
                    patch = _parse_patch(raw)
                    state = apply_incremental(s_before, c['C_confirmed_tids'], patch, c['P_problem_tids'], c['relation_schema'])
                    parse_ok = True
                except (ValueError, KeyError, TypeError):
                    state = [dict(t) for t in s_before]
                    parse_ok = False
                restored = 0
            else:
                out_set = parse_full_set(raw) if api_ok else None
                parse_ok = out_set is not None and api_ok
                if parse_ok:
                    try:
                        state, restored = apply_full(s_before, c['C_confirmed_tids'], out_set, c['relation_schema'])
                    except (ValueError, KeyError, TypeError):
                        state, restored, parse_ok = ([dict(t) for t in s_before], 0, False)
                else:
                    state = [dict(t) for t in s_before]
                    restored = 0
            ev = eval_arm(state, gold)
            nt = non_target_stats(s_before, c['P_problem_tids'], c['C_confirmed_tids'], state, gold)
            truncated = finish == 'length'
            rec[arm] = {'tp': ev['tp'], 'fp': ev['fp'], 'fn': ev['fn'], 'f1': ev['f1'], 'n_pred': ev['n_pred'], 'U': nt['U'], 'U_lost': nt['U_lost'], 'Cc': nt['Cc'], 'Cc_lost': nt['Cc_lost'], 'out_tokens': u.get('completion_tokens'), 'in_tokens': u.get('prompt_tokens'), 'total_tokens': u.get('total_tokens'), 'latency': g.get('latency'), 'parse_ok': bool(parse_ok), 'truncated': bool(truncated), 'api_ok': api_ok, 'restored': restored, 'finish': finish}
            arm_after[arm] = state
            raw_out.write(json.dumps({'event_id': c['event_id'], 'arm': arm, 'finish': finish, 'usage': u, 'latency': g.get('latency'), 'api_ok': api_ok, 'parse_ok': bool(parse_ok), 'restored': restored, 'raw': raw}, ensure_ascii=False) + '\n')
            if not api_ok or not parse_ok:
                failures.append({'event_id': c['event_id'], 'arm': arm, 'api_ok': api_ok, 'parse_ok': bool(parse_ok), 'finish': finish, 'truncated': truncated, 'error': g.get('error')})
        records.append(rec)
        rep_out.write(json.dumps({'event_id': c['event_id'], 'dataset': c['dataset'], 'family': c['family'], 's_before': s_before, **{f'after_{arm}': arm_after[arm] for arm in ('A', 'B', 'C')}}, ensure_ascii=False) + '\n')
    raw_out.close()
    rep_out.close()
    consist = {'n': 0, 'match': 0}
    for ci, c in enumerate(cases):
        if not c.get('s_after_tool_stored'):
            continue
        try:
            st = apply_incremental(c['s_before'], c['C_confirmed_tids'], c['stored_patch'], c['P_problem_tids'], c['relation_schema'])
        except (ValueError, KeyError, TypeError):
            continue
        A = sorted((key3(t) for t in st))
        B = sorted((key3(t) for t in c['s_after_tool_stored']))
        consist['n'] += 1
        consist['match'] += int(A == B)

    def partition(pred):
        return [r for r in records if pred(r)]
    parts = {'combined': records, 'autonomous': partition(lambda r: r['family'] == 'autonomous'), 'EV': partition(lambda r: r['family'] == 'EV'), 'ES': partition(lambda r: r['family'] == 'ES'), 'CC-ES': partition(lambda r: r['family'] == 'CC-ES'), 'forced_EV+ES': partition(lambda r: r['family'] in ('EV', 'ES'))}
    summary = {'n_cases': len(cases), 'families': dict(fam_counts), 'model': args.model, 'seed': args.seed, 'A_stored_apply_consistency': consist['match'] / consist['n'] if consist['n'] else None}
    for name, rs in parts.items():
        if not rs:
            continue
        summary[name] = aggregate(rs)
        summary[name + '__efficiency'] = {arm: efficiency(rs, arm) for arm in ('A', 'B', 'C')}
    summary['by_dataset'] = {}
    for ds in cfg['datasets']:
        rs = [r for r in records if r['dataset'] == ds]
        if rs:
            summary['by_dataset'][ds] = aggregate(rs)
    with open(os.path.join(OUT, 'e2_summary.json'), 'w') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, 'event_metrics.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['event_id', 'dataset', 'family', 'n_before', 'n_problem', 'n_confirmed', 'before_f1', 'A_f1', 'B_f1', 'C_f1', 'A_dtp', 'A_dfp', 'C_dtp', 'C_dfp'])
        for r in records:
            w.writerow([r['event_id'], r['dataset'], r['family'], r['n_before'], r['n_problem'], r['n_confirmed'], r['before']['f1'], r['A']['f1'], r['B']['f1'], r['C']['f1'], r['A']['tp'] - r['before']['tp'], r['A']['fp'] - r['before']['fp'], r['C']['tp'] - r['before']['tp'], r['C']['fp'] - r['before']['fp']])
    with open(os.path.join(OUT, 'quality_summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['partition', 'arm', 'n_events', 'n_samples', 'before_micro_f1', 'after_micro_f1', 'delta_tp', 'delta_fp', 'nontarget_loss', 'nontarget_den', 'confirmed_loss', 'confirmed_den'])
        for name, rs in parts.items():
            if not rs:
                continue
            agg = summary[name]
            for arm in ('A', 'B', 'C'):
                a = agg[arm]
                w.writerow([name, arm, agg['n_events'], agg['n_samples'], agg['before_micro_f1'], a['micro_f1'], a['delta_tp'], a['delta_fp'], a['nontarget_loss'], a['nontarget_loss_den'], a['confirmed_loss'], a['confirmed_loss_den']])
    with open(os.path.join(OUT, 'efficiency_summary.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['partition', 'arm', 'n', 'in_tokens_mean', 'out_tokens_mean', 'out_tokens_median', 'total_tokens_mean', 'latency_mean', 'parse_fail_rate', 'truncation_rate', 'api_fail_rate'])
        for name, rs in parts.items():
            if not rs:
                continue
            for arm in ('A', 'B', 'C'):
                e = summary[name + '__efficiency'][arm]
                w.writerow([name, arm, e['n'], e['in_tokens']['mean'], e['out_tokens']['mean'], e['out_tokens']['median'], e['total_tokens']['mean'], e['latency']['mean'], e['parse_fail_rate'], e['truncation_rate'], e['api_fail_rate']])
    with open(os.path.join(OUT, 'replay_manifest.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['event_id', 'dataset', 'family', 'n_problem', 'n_confirmed', 'n_before', 'eligible', 'parse_ok_A', 'parse_ok_B', 'parse_ok_C'])
        for r in records:
            w.writerow([r['event_id'], r['dataset'], r['family'], r['n_problem'], r['n_confirmed'], r['n_before'], 'yes', r['A']['parse_ok'], r['B']['parse_ok'], r['C']['parse_ok']])
    with open(os.path.join(OUT, 'failure_audit.json'), 'w') as f:
        json.dump({'n_failures': len(failures), 'A_stored_apply_consistency': summary['A_stored_apply_consistency'], 'failures': failures}, f, ensure_ascii=False, indent=2)
if __name__ == '__main__':
    main()
