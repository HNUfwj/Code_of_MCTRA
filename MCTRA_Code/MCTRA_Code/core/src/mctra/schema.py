from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

@dataclass
class TripleRecord:
    tid: int
    head: str
    relation: str
    tail: str
    head_type: str = ''
    rel_type: str = 'explicit'
    ev_score: float = 1.0
    rv_score: float = 1.0
    cc_score: float = 1.0
    es_score: float = 1.0
    status_tag: str = ''

@dataclass
class AgentRecord:
    triples: List[TripleRecord] = field(default_factory=list)
    raw_text: str = ''
    image_description: Optional[str] = None
    vg_dtr: Dict[str, float] = field(default_factory=dict)
    cc_assessment: Dict[str, Any] = field(default_factory=dict)
    conflict_detected: bool = False
    conflict_report: Optional[str] = None
    extract_call_count: int = 0
    schema: Dict[str, Any] = field(default_factory=dict)
    _tid_counter: int = 0
    sample_id: str = ''
    dataset_name: str = ''

    def next_tid(self) -> int:
        tid = self._tid_counter
        self._tid_counter += 1
        return tid

    def get_triple_by_tid(self, tid: int) -> Optional[TripleRecord]:
        for t in self.triples:
            if t.tid == tid:
                return t
        return None

    def add_triple(self, head: str, relation: str, tail: str, head_type: str='', rel_type: str='explicit') -> TripleRecord:
        t = TripleRecord(tid=self.next_tid(), head=head, relation=relation, tail=tail, head_type=head_type, rel_type=rel_type)
        self.triples.append(t)
        return t

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
