import os
import sys
import json
import argparse
import numpy as np
sys.path.insert(0, '/root/autodl-tmp')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common.data_io import load_config, round_dir, load_gold, iter_samples, read_json, HERE
from common.matching import greedy_align

def f1_and_matched(pred, gold):
    if len(pred) == 0 and len(gold) == 0:
        return (1.0, set())
    if len(pred) == 0 or len(gold) == 0:
        return (0.0, set())
    r = greedy_align([{'head': p.get('head', ''), 'relation': p.get('relation', ''), 'tail': p.get('tail', '')} for p in pred], gold)
    return (r.get('f1', 0.0), {pi for pi, gi in r.get('matched_pairs', [])})

def analyze_dataset(ds_name, ds_cfg, cfg, rd, image_descs):
    ed = round_dir(cfg, ds_name, rd)
    gold = load_gold(ds_cfg['dataset'], ds_cfg['data_dir'])
    cc_low = float(cfg['thresholds']['cc_low'])
    cf_abn = float(cfg['thresholds']['cf_abnormal'])
    samp = []
    fam = {}
    n_samples = 0
    for sid, sd in iter_samples(ed):
        pred = read_json(os.path.join(sd, 'extract', 'triples.json'))
        if pred is None:
            continue
        vg = read_json(os.path.join(sd, 'quality', 'vg_dtr.json'), {}) or {}
        f1, matched = f1_and_matched(pred, gold.get(sid, []))
        n_samples += 1
        samp.append({'f1': f1, 'dims': [float(vg.get(k, 0.0) or 0.0) for k in ('EV', 'RV', 'CC', 'ES', 'CF', 'composite')], 'cc': None if 'CC' not in vg else float(vg['CC']), 'cf': None if 'CF' not in vg else float(vg['CF']), 'has_image': bool(image_descs.get(sid))})
    F1 = np.array([s['f1'] for s in samp], float)
    n = len(samp)

    def e1c_block(vals, thresh, low_is_bad=True):
        arr = np.array([np.nan if v is None else v for v in vals], float)
        valid = ~np.isnan(arr)
        low = valid & (arr < thresh if low_is_bad else arr >= thresh)
        high = valid & (arr >= thresh if low_is_bad else arr < thresh)
        mlo = float(F1[low].mean()) if low.any() else None
        mhi = float(F1[high].mean()) if high.any() else None
        elo = float((F1[low] < 0.5).mean()) if low.any() else None
        ehi = float((F1[high] < 0.5).mean()) if high.any() else None
        return {'n_low': int(low.sum()), 'mean_f1_low': round(mlo, 4) if mlo is not None else None, 'err_rate_low': round(elo, 4) if elo is not None else None, 'n_high': int(high.sum()), 'mean_f1_high': round(mhi, 4) if mhi is not None else None, 'err_rate_high': round(ehi, 4) if ehi is not None else None, 'diff_mean_f1_low_minus_high': round(mlo - mhi, 4) if mlo is not None and mhi is not None else None}
    e1c = {'CC<0.5': e1c_block([s['cc'] for s in samp], cc_low), 'CF<1.0': e1c_block([s['cf'] for s in samp], cf_abn)}
    return {'n_samples': n_samples, 'e1c': e1c}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--round', default='R1')
    args = ap.parse_args()
    cfg = load_config()
    rd = args.round
    out = {'round': rd, 'datasets': {}}
    for ds_name in cfg['datasets']:
        ds_cfg = cfg['datasets'][ds_name]
        ed = round_dir(cfg, ds_name, rd)
        image_descs = read_json(os.path.join(ed, 'image_descs.json'), {}) or {}
        r = analyze_dataset(ds_name, ds_cfg, cfg, rd, image_descs)
        out['datasets'][ds_name] = r
    outp = os.path.join(HERE, 'data', f'offline_{rd}.json')
    with open(outp, 'w') as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
if __name__ == '__main__':
    main()
