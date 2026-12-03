import ast, json, os
ROOT = os.environ.get('MCTRA_PROJECT_ROOT', '/root/autodl-tmp')
JMERE_REL_MAP = {'peer': '/per/per/peer', 'member_of': '/per/org/member_of', 'contain': '/loc/loc/contain', 'present_in': '/per/misc/present_in', 'locate_at': '/org/loc/locate_at', 'place_of_residence': '/per/loc/place_of_residence', 'alternate_names': '/per/per/alternate_names', 'held_on': '/misc/loc/held_on', 'subsidiary': '/org/org/subsidiary', 'couple': '/per/per/couple', 'nationality': '/per/misc/nationality', 'part_of': '/misc/misc/part_of', 'place_of_birth': '/per/loc/place_of_birth', 'awarded': '/per/misc/awarded', 'charges': '/per/per/charges', 'parent': '/per/per/parent', 'siblings': '/per/per/siblings', 'alumi': '/per/per/alumi', 'neighbor': '/per/per/neighbor', 'race': '/per/misc/race', 'religion': '/per/misc/religion'}

def load_gold(ds_name):
    if ds_name == 'jmere':
        raw = json.load(open(f'{ROOT}/datasets/JMERE/dataset/V2/new_test.json'))
        triples = []
        for s in raw:
            for lg in s['label_list']:
                for lab in lg:
                    triples.append((lab['beg_ent']['name'], JMERE_REL_MAP.get(lab['relation'], lab['relation']), lab['sec_ent']['name']))
    else:
        if ds_name == 'mnre':
            path = f'{ROOT}/datasets/MNRE/mnre_img/mnre_txt/mnre_test.txt'
        else:
            path = f'{ROOT}/datasets/MRE-MI-dataset/dataset/test.txt'
        triples = []
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            try:
                d = ast.literal_eval(line)
            except Exception:
                continue
            rel = d.get('relation')
            if rel in (None, 'None', 'NONE'):
                continue
            h, t = (d.get('h', {}), d.get('t', {}))
            triples.append((h.get('name', '') if isinstance(h, dict) else '', rel, t.get('name', '') if isinstance(t, dict) else ''))
    return triples

def load_method_triples(method, ds_name, round_name):
    if method == 'Self-Refine':
        base = f'{ROOT}/baselines/self-refine-main/outputs_re_qwen32/{ds_name}/{round_name}'
    else:
        rounds = {'jmere': {'R1': 'JMERE_R1', 'R2': 'JMERE_R2', 'R3': 'JMERE_R3'}, 'mnre': {'R1': 'MNRE_R1', 'R2': 'MNRE_R2', 'R3': 'MNRE_R3'}, 'mre-mi': {'R1': 'MRE-MI_R1', 'R2': 'MRE-MI_R2', 'R3': 'MRE-MI_R3'}}
        base = f'{ROOT}/results/{rounds[ds_name][round_name]}/{method}'
        while os.path.isdir(os.path.join(base, ds_name)):
            base = os.path.join(base, ds_name)
    triples = []
    for fname in sorted(os.listdir(base)):
        sd = os.path.join(base, fname)
        if not os.path.isdir(sd) or '_test_' not in fname:
            continue
        tp = os.path.join(sd, 'extract', 'triples.json')
        if not os.path.exists(tp):
            continue
        try:
            data = json.load(open(tp, encoding='utf-8'))
            items = data if isinstance(data, list) else data.get('triples', [])
        except Exception:
            continue
        for t in items:
            triples.append((t.get('head', ''), t.get('relation', ''), t.get('tail', '')))
    return triples
