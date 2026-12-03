from __future__ import annotations
from ..tool_base import Observation, Tool

def create_investigate_conflict_tool(agent, nli_predict_batch=None) -> Tool:

    def execute(args: dict) -> Observation:
        suspect_tids = args.get('suspect_tids', [])
        if not suspect_tids:
            return Observation(success=True, summary='[SKIPPED] No suspect_tids provided')
        if isinstance(suspect_tids, str):
            s = suspect_tids.strip()
            try:
                import json as _json
                parsed = _json.loads(s)
                suspect_tids = parsed if isinstance(parsed, list) else [parsed]
            except Exception:
                import re
                suspect_tids = re.findall('\\d+', s)
        suspect_tids = [int(tid) for tid in suspect_tids if isinstance(tid, (int, float, str)) and str(tid).strip().isdigit()]
        record = agent._record
        tid_map = {t.tid: t for t in record.triples}
        triples = []
        valid_tids = []
        for tid in suspect_tids:
            if tid in tid_map:
                triples.append(tid_map[tid])
                valid_tids.append(tid)
        if not triples:
            return Observation(success=True, summary='[SKIPPED] No matching triples found')
        hypotheses = [f'{t.head} {t.relation} {t.tail}' for t in triples]
        predict_batch = nli_predict_batch
        if predict_batch is None and hasattr(agent, 'nli_model') and agent.nli_model:
            predict_batch = agent.nli_model.predict_batch
        if predict_batch is None:
            return Observation(success=False, summary='[ERROR] NLI model not available for conflict investigation')
        text_entailments = predict_batch([record.raw_text[:2000]] * len(triples), hypotheses)
        if record.image_description:
            image_entailments = predict_batch([record.image_description[:1000]] * len(triples), hypotheses)
        else:
            image_entailments = [0.5] * len(triples)
        report = []
        for i, tid in enumerate(valid_tids):
            te, ie = (text_entailments[i], image_entailments[i])
            triple = triples[i]
            triple_str = f'({triple.head}, {triple.relation}, {triple.tail})'
            if te > 0.7 and ie < 0.3:
                report.append(f'tid={tid} {triple_str}: text supports but image contradicts -> entity-level conflict')
            elif te < 0.3 and ie < 0.3:
                report.append(f'tid={tid} {triple_str}: neither text nor image supports -> suspected hallucination')
            elif te < 0.5 and ie > 0.7:
                report.append(f'tid={tid} {triple_str}: image supports but text insufficient -> visual supplementary info')
            else:
                report.append(f'tid={tid} {triple_str}: ambiguous consistency (te={te:.2f}, ie={ie:.2f}), recommend keeping with low-confidence tag')
        record.conflict_report = '\n'.join(report)
        return Observation(success=True, data={'conflict_report': report, 'text_entailments': text_entailments, 'image_entailments': image_entailments}, summary='[CONFLICT REPORT]\n' + '\n'.join(report))
    return Tool(name='investigate_conflict', description='Investigate cross-modal conflicts using NLI. Provide suspect_tids from the quality controller; return evidence diagnostics.', parameters={'type': 'object', 'properties': {'suspect_tids': {'type': 'array', 'items': {'type': 'integer'}, 'description': 'Candidate IDs selected by the quality controller'}}, 'required': ['suspect_tids']}, execute=execute)
