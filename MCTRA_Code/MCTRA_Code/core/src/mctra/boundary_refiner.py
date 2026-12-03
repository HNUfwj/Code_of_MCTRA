from __future__ import annotations
import re
from typing import List

def _clean_entity(e: str) -> str:
    e = e.strip()
    e = re.sub('\\s+#\\d+\\s*$', '', e)
    e = re.sub('^#', '', e)
    e = e.rstrip('.,;:!?\'"')
    if e.startswith('@') and len(e) > 1:
        pass
    return e.strip()

def _find_best_span(entity_lower: str, text_lower: str, text: str) -> str | None:
    if not entity_lower.strip():
        return None
    match = re.search('(?<!\\w)' + re.escape(entity_lower) + '(?!\\w)', text, flags=re.IGNORECASE)
    return match.group(0) if match else None

def refine_entities(triples: List, raw_text: str) -> List:
    if not triples or not raw_text:
        return triples
    text_lower = raw_text.lower()
    for t in triples:
        head_clean = _clean_entity(t.head)
        tail_clean = _clean_entity(t.tail)
        if head_clean.lower() not in text_lower or head_clean != t.head:
            best = _find_best_span(head_clean.lower(), text_lower, raw_text)
            if best and best.lower() != t.head.lower():
                t.head = best
            elif head_clean != t.head:
                t.head = head_clean
        if tail_clean.lower() not in text_lower or tail_clean != t.tail:
            best = _find_best_span(tail_clean.lower(), text_lower, raw_text)
            if best and best.lower() != t.tail.lower():
                t.tail = best
            elif tail_clean != t.tail:
                t.tail = tail_clean
    return triples
