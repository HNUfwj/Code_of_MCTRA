import json
from pathlib import Path
DEFAULT_CONFIG = {'model': 'Qwen3-VL-32B', 'base_url': 'http://localhost:8000/v1', 'nli_model': 'cross-encoder/nli-deberta-v3-base', 'max_iterations': 9, 'fixed_method': {'demonstrations': 6, 'mandatory_revisions': 2, 'filter_cc_below': 0.5, 'filter_es_at_most': 0.8, 'precision_es_below': 0.6, 'normalization_ev_below': 0.5, 'protect_ev': 1.0, 'protect_rv': 1.0, 'protect_es': 0.95, 'protect_cc': 0.75, 'cc_consistent': 1.0, 'cc_conflicting': 0.3, 'cc_nli_threshold': 0.5, 'diminishing_increment': 0.01, 'diminishing_rounds': 2, 'entity_pair_sentence_distance': 2, 'nli_max_length': 256, 'generation_temperature': 0, 'generation_max_tokens': 2048, 'image_temperature': 0.1, 'image_max_tokens': 512, 'timeout_seconds': 300, 'cc_judge_max_tokens': 512}, 'evaluation': {'matching': 'source_rules', 'class_scope': 'gold_positive', 'zero_division': 0}}

def load_config(path=None):
    config = json.loads(json.dumps(DEFAULT_CONFIG))
    if path is not None:
        supplied = json.loads(Path(path).read_text(encoding='utf-8'))
        unknown = set(supplied) - set(config)
        if unknown:
            raise ValueError(f'Unknown configuration fields: {sorted(unknown)}')
        if supplied.get('fixed_method', config['fixed_method']) != config['fixed_method']:
            raise ValueError('The fixed main-method profile must match the implemented rules')
        config.update(supplied)
    if type(config['max_iterations']) is not int or config['max_iterations'] < 1:
        raise ValueError('max_iterations must be a positive integer')
    if config['evaluation'] != DEFAULT_CONFIG['evaluation']:
        raise ValueError('Use the evaluation entry point to select a matching protocol')
    return config
