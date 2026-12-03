import os
import json
import ast
ROOT = os.environ.get('MCTRA_PROJECT_ROOT', '/root/autodl-tmp')
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_config():
    import yaml
    with open(os.path.join(HERE, 'config.yaml')) as f:
        return yaml.safe_load(f)

def round_dir(cfg, ds_name, round_name):
    ds = cfg['datasets'][ds_name]
    run = ds['rounds'][round_name]
    return os.path.join(cfg['results_root'], run, 'ExpFlow')

def load_gold(dataset_name, data_dir):
    base = os.path.join(ROOT, data_dir)
    gold = {}
    if dataset_name == 'jmere':
        with open(os.path.join(base, 'dataset/V2/new_test.json')) as f:
            raw = json.load(f)
        for i, s in enumerate(raw):
            sid = f'jmere_test_{i}'
            triples = []
            for label_group in s['label_list']:
                for label in label_group:
                    triples.append({'head': label['beg_ent']['name'], 'relation': label['relation'], 'tail': label['sec_ent']['name']})
            gold[sid] = triples
    elif dataset_name == 'mnre':
        with open(os.path.join(base, 'mnre_img/mnre_txt/mnre_test.txt')) as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    d = ast.literal_eval(line)
                except Exception:
                    continue
                sid = f'mnre_test_{i}'
                rel = d.get('relation', 'None')
                if rel in ('None', None, 'NONE'):
                    gold[sid] = []
                else:
                    h, t = (d.get('h', {}), d.get('t', {}))
                    gold[sid] = [{'head': h.get('name', '') if isinstance(h, dict) else '', 'relation': rel, 'tail': t.get('name', '') if isinstance(t, dict) else ''}]
    else:
        with open(os.path.join(base, 'dataset/test.txt')) as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    d = ast.literal_eval(line)
                except Exception:
                    continue
                sid = f'mre-mi_test_{i}'
                rel = d.get('relation', 'None')
                if rel in ('None', None, 'NONE'):
                    gold[sid] = []
                else:
                    h, t = (d.get('h', {}), d.get('t', {}))
                    gold[sid] = [{'head': h.get('name', '') if isinstance(h, dict) else '', 'relation': rel, 'tail': t.get('name', '') if isinstance(t, dict) else ''}]
    return gold

def iter_samples(expflow_dir):
    if not os.path.isdir(expflow_dir):
        return
    for name in sorted(os.listdir(expflow_dir)):
        full = os.path.join(expflow_dir, name)
        if os.path.isdir(full) and '_test_' in name:
            yield (name, full)

def read_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default
