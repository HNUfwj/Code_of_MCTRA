from __future__ import annotations
from typing import Dict, List, Optional
RELATION_DIRECTION = {'/per/org/member_of': ('PER', 'ORG'), '/per/loc/place_of_birth': ('PER', 'LOC'), '/per/loc/place_of_residence': ('PER', 'LOC'), '/per/misc/nationality': ('PER', 'MISC'), '/per/misc/race': ('PER', 'MISC'), '/per/misc/religion': ('PER', 'MISC'), '/per/misc/awarded': ('PER', 'MISC'), '/per/per/parent': ('PER', 'PER'), '/per/per/charges': ('PER', 'PER'), '/per/per/alumi': ('PER', 'PER'), '/org/loc/locate_at': ('ORG', 'LOC'), '/org/org/subsidiary': ('ORG', 'ORG'), '/loc/loc/contain': ('LOC', 'LOC'), '/misc/loc/held_on': ('MISC', 'LOC'), '/misc/misc/part_of': ('MISC', 'MISC'), '/per/per/peer': None, '/per/per/couple': None, '/per/per/siblings': None, '/per/per/neighbor': None, '/per/per/alternate_names': None, '/per/misc/present_in': None}

def verify_direction(triples: List, schema: Optional[Dict]=None, raw_text: str='') -> List:
    if not triples:
        return triples
    entity_types = [et.upper() for et in schema.get('entity_types', [])] if schema else []
    text_lower = raw_text.lower() if raw_text else ''

    def get_first_pos(entity: str) -> int:
        idx = text_lower.find(entity.lower().strip())
        return idx if idx >= 0 else 999999
    for t in triples:
        rel = t.relation.strip()
        constraint = RELATION_DIRECTION.get(rel)
        if constraint is None:
            continue
        expected_head_type, expected_tail_type = constraint
        head_type = (t.head_type or '').upper().strip()
        if not head_type or head_type not in entity_types:
            head_type = 'PER'
        should_swap = False
        if head_type and head_type != expected_head_type:
            should_swap = True
        if not should_swap and expected_head_type == 'PER' and (expected_tail_type == 'PER'):
            head_pos = get_first_pos(t.head)
            tail_pos = get_first_pos(t.tail)
            if tail_pos < head_pos and head_pos - tail_pos > 20:
                should_swap = True
        if should_swap:
            t.head, t.tail = (t.tail, t.head)
    return triples

