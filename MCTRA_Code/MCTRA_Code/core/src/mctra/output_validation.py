import json
import re

def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON field')
        result[key] = value
    return result

def validate_triple_list(data, allow_tid=False):
    if not isinstance(data, list):
        raise ValueError('A JSON array is required')
    allowed = {'head', 'relation', 'tail', 'head_type'} | ({'tid'} if allow_tid else set())
    result = []
    for item in data:
        if not isinstance(item, dict) or not set(item) <= allowed:
            raise ValueError('Invalid triple object or field')
        if any((not isinstance(item.get(k), str) or not item[k].strip() for k in ('head', 'relation', 'tail'))):
            raise ValueError('Triple fields must be nonempty strings')
        if 'head_type' in item and (not isinstance(item['head_type'], str)):
            raise ValueError('Entity type must be a string')
        if 'tid' in item and type(item['tid']) is not int:
            raise ValueError('Candidate ID must be an integer')
        value = {k: item[k].strip() for k in ('head', 'relation', 'tail')}
        value['head_type'] = item.get('head_type', '').strip()
        if allow_tid and 'tid' in item:
            value['tid'] = item['tid']
        result.append(value)
    return result

def parse_triple_list(raw, allow_tid=False):
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    text = re.sub('^<think>.*?</think>\\s*', '', text, flags=re.DOTALL).strip()
    if text.startswith('```'):
        match = re.fullmatch('```(?:json)?\\s*([\\s\\S]*?)\\s*```', text)
        if not match:
            return None
        text = match.group(1)
    try:
        return validate_triple_list(json.loads(text, object_pairs_hook=_unique_object), allow_tid)
    except (ValueError, TypeError):
        return None
