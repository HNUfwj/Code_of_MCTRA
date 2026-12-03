from __future__ import annotations
import re
from typing import List

def _split_sentences(text: str) -> List[str]:
    if not text:
        return []
    raw = re.split('[.!?\\n]+', text)
    return [s.strip() for s in raw if s.strip() and len(s.strip()) > 3]

def _entity_in_sentence(entity: str, sentence: str) -> bool:
    e = entity.lower().strip()
    s = sentence.lower()
    if e in s:
        return True
    words = e.split()
    if len(words) > 1:
        return all((w in s for w in words if len(w) >= 3))
    return False

def _cooccurrence_distance(head: str, tail: str, sentences: List[str]) -> int:
    head_idx = -1
    tail_idx = -1
    for i, sent in enumerate(sentences):
        if head_idx == -1 and _entity_in_sentence(head, sent):
            head_idx = i
        if tail_idx == -1 and _entity_in_sentence(tail, sent):
            tail_idx = i
        if head_idx >= 0 and tail_idx >= 0:
            break
    if head_idx == -1 or tail_idx == -1:
        return 999
    return abs(head_idx - tail_idx)

def filter_unrelated_pairs(triples: List, raw_text: str, max_distance: int=2) -> List:
    if not triples or not raw_text:
        return triples
    sentences = _split_sentences(raw_text)
    if len(sentences) <= 5:
        return triples
    kept = []
    for t in triples:
        dist = _cooccurrence_distance(t.head, t.tail, sentences)
        if dist <= max_distance:
            kept.append(t)
        else:
            t.status_tag = t.status_tag + ';filtered_pair' if t.status_tag else 'filtered_pair'
    return kept

