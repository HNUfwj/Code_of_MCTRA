import os
import sys
import json
import glob
import argparse
import numpy as np
sys.path.insert(0, '/root/autodl-tmp')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.data_io import load_config, load_gold, HERE
from common.matching import greedy_align
DS_PREFIX = [('mre-mi_', 'MRE-MI'), ('jmere_', 'JMERE'), ('mnre_', 'MNRE')]

def detect_ds(sid):
    for p, name in DS_PREFIX:
        if sid.startswith(p):
            return name
    return None

def f1_and_matched(pred, gold):
    if len(pred) == 0 and len(gold) == 0:
        return (1.0, set())
    if len(pred) == 0 or len(gold) == 0:
        return (0.0, set())
    r = greedy_align([{'head': p.get('head', ''), 'relation': p.get('relation', ''), 'tail': p.get('tail', '')} for p in pred], gold)
    return (r.get('f1', 0.0), {pi for pi, gi in r.get('matched_pairs', [])})

def triple_is_gold(t, gold):
    if not gold:
        return False
    r = greedy_align([{'head': t['head'], 'relation': t['relation'], 'tail': t['tail']}], gold)
    return r.get('exact_tp', 0) > 0

def _wcorr(x, y, w):
    sw = w.sum()
    if sw <= 0:
        return 0.0
    mx = (w * x).sum() / sw
    my = (w * y).sum() / sw
    vx = (w * (x - mx) ** 2).sum() / sw
    vy = (w * (y - my) ** 2).sum() / sw
    if vx <= 0 or vy <= 0:
        return 0.0
    return float((w * (x - mx) * (y - my)).sum() / sw / np.sqrt(vx * vy))

def mean_value(vals):
    return round(float(np.mean(vals)), 4) if len(vals) else None

def load_events_single_dir(sd):
    p = os.path.join(sd, '_supp', 'events.jsonl')
    if not os.path.isfile(p):
        return None
    evs = []
    for line in open(p):
        line = line.strip()
        if not line:
            continue
        try:
            evs.append(json.loads(line))
        except Exception:
            continue
    return evs

def iter_sample_event_dirs(glob_pat):
    for f in glob.glob(glob_pat):
        sd = os.path.dirname(os.path.dirname(f))
        yield (sd, f)

def analyze(glob_pat, cfg):
    golds = {}

    def gold_for(sid, ds):
        if ds not in golds:
            dc = cfg['datasets'][ds]
            golds[ds] = load_gold(dc['dataset'], dc['data_dir'])
        return golds[ds].get(sid, [])
    FA = {}
    E3A = {}
    E3B = {}
    E3E = {}
    stage_audits = {}
    n_dirs = 0
    n_used = 0
    for sd, _f in iter_sample_event_dirs(glob_pat):
        n_dirs += 1
        evs = load_events_single_dir(sd)
        if not evs:
            continue
        init = next((e for e in evs if e.get('event') == 'initial_candidates'), None)
        fin = next((e for e in evs if e.get('event') == 'finish'), None)
        sid = (init or fin or evs[0]).get('sample_id') or os.path.basename(sd)
        ds = detect_ds(sid)
        if ds is None:
            continue
        gold = gold_for(sid, ds)
        for event in evs:
            if event.get('event') == 'filter':
                groups = {'filtering': event.get('applied_edits', {})}
            elif event.get('event') == 'revise':
                phases = event.get('phase_edits')
                groups = {k: phases.get(k, {}) for k in ('patch', 'postprocessing')} if phases else {'legacy_unclassified': event.get('applied_edits', {})}
            else:
                continue
            for stage, edits in groups.items():
                audit = stage_audits.setdefault(ds, {}).setdefault(stage, dict(events=0, deleted=0, deleted_gold=0, deleted_nongold=0, added=0, modified=0))
                audit['events'] += 1
                audit['added'] += len(edits.get('added', []))
                audit['modified'] += len(edits.get('modified', []))
                for triple in edits.get('deleted', []):
                    audit['deleted'] += 1
                    audit['deleted_gold' if triple_is_gold(triple, gold) else 'deleted_nongold'] += 1
        n_used += 1
        if init and init.get('first_assess_scored'):
            fa = init['first_assess_scored']
            f1_b, matched_b = f1_and_matched(fa, gold)
            labels = np.array([1 if i in matched_b else 0 for i in range(len(fa))], float)
            fa_store = FA.setdefault(ds, {'EV': [], 'RV': [], 'ES': []})
            for d, key in [('EV', 'ev'), ('RV', 'rv'), ('ES', 'es')]:
                fa_store[d].append((np.array([float(t.get(key, 0) or 0) for t in fa]), labels))
        for e in evs:
            if e.get('event') != 'revise':
                continue
            fam = 'autonomous'
            if e.get('forced'):
                fam = e.get('revise_mode') or 'forced'
                reason = e.get('force_reason') or ''
                if 'CC' in reason and 'ES<' in reason:
                    fam = 'CC-ES'
                elif 'EV<' in reason:
                    fam = 'EV'
                elif 'ES<' in reason:
                    fam = 'ES'
            a = E3A.setdefault(ds, {'del_total': 0, 'del_nongold': 0, 'del_gold': 0, 'add_total': 0, 'add_gold': 0, 'add_nongold': 0, 'mod_total': 0, 'mod_before_gold': 0, 'mod_after_gold': 0})
            ed = e.get('applied_edits') or {}
            for t in ed.get('deleted', []):
                a['del_total'] += 1
                if triple_is_gold(t, gold):
                    a['del_gold'] += 1
                else:
                    a['del_nongold'] += 1
            for t in ed.get('added', []):
                a['add_total'] += 1
                if triple_is_gold(t, gold):
                    a['add_gold'] += 1
                else:
                    a['add_nongold'] += 1
            for m in ed.get('modified', []):
                a['mod_total'] += 1
                if triple_is_gold(m['before'], gold):
                    a['mod_before_gold'] += 1
                if triple_is_gold(m['after'], gold):
                    a['mod_after_gold'] += 1
            b = E3B.setdefault(ds, {}).setdefault(fam, {'events': 0, 'del': 0, 'del_gold': 0, 'add': 0, 'add_gold': 0, 'mod': 0})
            b['events'] += 1
            b['del'] += len(ed.get('deleted', []))
            b['del_gold'] += sum((1 for t in ed.get('deleted', []) if triple_is_gold(t, gold)))
            b['add'] += len(ed.get('added', []))
            b['add_gold'] += sum((1 for t in ed.get('added', []) if triple_is_gold(t, gold)))
            b['mod'] += len(ed.get('modified', []))
        if init and init.get('first_assess_scored') is not None and fin and (fin.get('final_triples') is not None):
            f1_first, _ = f1_and_matched(init['first_assess_scored'], gold)
            f1_final, _ = f1_and_matched(fin['final_triples'], gold)
            comp_first = (init.get('vg_dtr_after') or {}).get('composite', 0.0) or 0.0
            comp_final = (fin.get('vg_dtr_final') or {}).get('composite', 0.0) or 0.0
            E3E.setdefault(ds, []).append((f1_final - f1_first, comp_final - comp_first))
    out = {'n_dirs': n_dirs, 'n_used': n_used, 'datasets': {}}
    for ds in cfg['datasets']:
        r = {}
        if ds in FA:
            e1b = {}
            for d in ('EV', 'RV', 'ES'):
                cl = FA[ds][d]
                if not cl:
                    continue
                X = np.concatenate([c[0] for c in cl])
                Y = np.concatenate([c[1] for c in cl])
                r0 = _wcorr(X, Y, np.ones_like(X))
                e1b[d] = {'n_triples': int(len(X)), 'n_gold': int((Y == 1).sum()), 'point_biserial_r': round(r0, 4)}
            r['E1B_first_assess'] = e1b
        if ds in E3A:
            a = E3A[ds]
            a['del_nongold_frac'] = round(a['del_nongold'] / a['del_total'], 4) if a['del_total'] else None
            a['add_gold_frac'] = round(a['add_gold'] / a['add_total'], 4) if a['add_total'] else None
            r['E3A_applied_gold_transition'] = a
        if ds in E3B:
            r['E3B_by_family'] = E3B[ds]
        if ds in E3E:
            arr = np.array(E3E[ds], float)
            df1 = arr[:, 0]
            dcomp = arr[:, 1]
            m1 = mean_value(df1)
            m2 = mean_value(dcomp)
            r['E3E_net_change'] = {'n_samples': len(arr), 'mean_delta_f1': m1, 'mean_delta_composite': m2, 'n_f1_improved': int((df1 > 1e-09).sum()), 'n_f1_worsened': int((df1 < -1e-09).sum())}
        r['operation_stage_audit'] = stage_audits.get(ds, {})
        out['datasets'][ds] = r
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glob', default=os.path.join(HERE, 'rerun', '*', '*', '*', '_supp', 'events.jsonl'))
    ap.add_argument('--out', default=os.path.join(HERE, 'data', 'strict_supp.json'))
    args = ap.parse_args()
    cfg = load_config()
    out = analyze(args.glob, cfg)
    with open(args.out, 'w') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
if __name__ == '__main__':
    main()
