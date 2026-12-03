import json
from typing import List

def build_extraction_prompt(text: str, entity_types: List[str], relation_types: List[str], synonym_dict=None, img_desc=None, short_text_threshold=50, few_shot=None) -> str:
    prompt = 'Extract source-supported entity-relation triples. Discover entities from the source text.\n'
    prompt += 'Use only the supplied relation schema. Image descriptions provide disambiguating context; do not invent missing text entities.\n'
    prompt += 'Entity co-occurrence alone is not sufficient relation evidence. Preserve relation direction. Do not output pronouns or URLs as entities.\n'
    prompt += 'Schema: ' + json.dumps({'entity_types': entity_types, 'relation_types': relation_types, 'synonym_dict': synonym_dict or {}}, ensure_ascii=False)
    prompt += '\n## EXAMPLES\n'
    for index, item in enumerate(few_shot or []):
        prompt += f"\nExample {index + 1}:\nText: {item['text']}\nOutput: {json.dumps(item['triples'], ensure_ascii=False)}\n"
    prompt += '\nReturn only a JSON array. Each object requires head, relation, and tail, with optional head_type. Return [] when no supported triples exist.\n'
    prompt += '\nSource text:\n' + text
    if img_desc:
        prompt += '\nImage description:\n' + img_desc
    return prompt

