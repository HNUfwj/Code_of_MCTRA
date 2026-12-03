from __future__ import annotations
import argparse, json, os
from collections import defaultdict
import numpy as np
import torch
ROOT = os.environ.get('MCTRA_PROJECT_ROOT', '/root/autodl-tmp')
from kg_io import load_gold, load_method_triples
from rotate_model import train_rotate, DIM, DEVICE, SEEDS, METHODS, ROUNDS, DATASETS

def compose_rel(model, r1_idx, r2_idx):
    r1 = model.rel_emb(torch.tensor(r1_idx, device=DEVICE))
    r2 = model.rel_emb(torch.tensor(r2_idx, device=DEVICE))
    r1_re, r1_im = r1.chunk(2, dim=-1)
    r2_re, r2_im = r2.chunk(2, dim=-1)
    re = r1_re * r2_re - r1_im * r2_im
    im = r1_re * r2_im + r1_im * r2_re
    return torch.cat([re, im], dim=-1)

def build_queries(gold_idx):
    h2rt = defaultdict(list)
    for h, r, t in gold_idx:
        h2rt[h].append((r, t))
    ht2hop = defaultdict(set)
    for h, r1, m in gold_idx:
        for r2, t in h2rt[m]:
            if t != h:
                ht2hop[h, r1, r2].add(t)
    queries = [(h, r1, r2, min(tails)) for (h, r1, r2), tails in ht2hop.items()]
    return (queries, ht2hop)

def _filtered_rank(scores_np, correct_idx, correct_set):
    s_t = scores_np[correct_idx]
    mask = np.ones(len(scores_np), dtype=bool)
    for c in correct_set:
        mask[c] = False
    return 1 + int(np.sum(scores_np[mask] > s_t))

def evaluate_mh_compose(model, queries, ht2hop, n_ent):
    model.eval()
    ent_emb = model.ent_emb.weight
    mrr = 0.0
    hits1 = 0
    with torch.no_grad():
        for h, r1, r2, t in queries:
            r_comp = compose_rel(model, r1, r2)
            h_rot = model._rotate(ent_emb[h], r_comp)
            scores = -torch.norm(h_rot.unsqueeze(0) - ent_emb, dim=1).cpu().numpy()
            rank = _filtered_rank(scores, t, ht2hop[h, r1, r2])
            mrr += 1.0 / rank
            if rank == 1:
                hits1 += 1
    n = len(queries)
    return {'mrr': mrr / n, 'hits1': hits1 / n}

def load_method_train_triples(method, ds, ent2idx, rel2idx):
    triples = set()
    for r in ROUNDS:
        for h, rn, t in load_method_triples(method, ds, r):
            if h in ent2idx and rn in rel2idx and (t in ent2idx):
                triples.add((ent2idx[h], rel2idx[rn], ent2idx[t]))
    return list(triples)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default=None)
    ap.add_argument('--seeds', nargs='*', type=int, default=SEEDS)
    ap.add_argument('--methods', nargs='*', default=METHODS)
    ap.set_defaults(mode='compose')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()
    report = {}
    for ds_name, ds in DATASETS.items():
        if args.dataset and ds_name != args.dataset:
            continue
        gold = load_gold(ds)
        ents = sorted(set((e for h, r, t in gold for e in (h, t))))
        rels = sorted(set((r for _, r, _ in gold)))
        ent2idx = {e: i for i, e in enumerate(ents)}
        rel2idx = {r: i for i, r in enumerate(rels)}
        n_ent, n_rel = (len(ents), len(rels))
        gold_idx = [(ent2idx[h], rel2idx[r], ent2idx[t]) for h, r, t in gold]
        queries, ht2hop = build_queries(gold_idx)
        print(f"\n{'=' * 70}\n  {ds_name}  ({len(gold)} gold, {len(queries)} 2-hop queries, {n_ent} ent, {n_rel} rel, mode={args.mode})\n{'=' * 70}")
        ds_report = {}
        for method in args.methods:
            train_idx = load_method_train_triples(method, ds, ent2idx, rel2idx)
            print(f'\n[{method}] train KG = {len(train_idx)} triples')
            per_seed = []
            for seed in args.seeds:
                model = train_rotate(train_idx, n_ent, n_rel, DIM, seed)
                m = evaluate_mh_compose(model, queries, ht2hop, n_ent)
                per_seed.append(m)
                print(f"  seed {seed}: MRR={m['mrr']:.4f} H@1={m['hits1']:.4f}")
            ds_report[method] = {k: {'mean': float(np.mean([s[k] for s in per_seed])), 'sd': float(np.std([s[k] for s in per_seed])), 'per_seed': [s[k] for s in per_seed]} for k in ['mrr', 'hits1']}
        report[ds_name] = {'n_queries': len(queries), 'methods': ds_report}
    print('\n' + '=' * 90)
    print(f'  Two-hop evaluation 2-hop (mode={args.mode}, filtered MRR / Hits@1)  50-seed mean ± sd')
    print('=' * 90)
    for ds_name, ds_report in report.items():
        nq = ds_report['n_queries']
        methods = ds_report['methods']
        print(f'\n## {ds_name}  ({nq} queries)')
        print(f"  {'Method':<12} {'MRR':>16} {'Hits@1':>16}")
        print('  ' + '-' * 80)
        for method in sorted(methods, key=lambda m: -methods[m]['mrr']['mean']):
            r = methods[method]
            print(f"  {method:<12} {r['mrr']['mean']:.4f}±{r['mrr']['sd']:.4f}   {r['hits1']['mean']:.4f}±{r['hits1']['sd']:.4f}")
    out = args.out or f'{ROOT}/downstream/multi_hop_{args.mode}_results.json'
    json.dump(report, open(out, 'w'), ensure_ascii=False, indent=2)
    print(f'\nSaved to {out}')
if __name__ == '__main__':
    main()
