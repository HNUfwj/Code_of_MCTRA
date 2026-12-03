import base64
import json
import mimetypes
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from .schema import AgentRecord
from .boundary_refiner import refine_entities
from .direction_verifier import verify_direction
from .entity_pair_filter import filter_unrelated_pairs
from .tools.extract_triples import _extract_initial, _extract_revise
from .tools.investigate_conflict import create_investigate_conflict_tool
from .tools.semantic_scorer import auto_quality_audit, nli_predict_batch, compute_cf
from .prompts import controller_prompt

def decode_object(raw):
    text = raw.strip()
    if text.startswith('```'):
        text = text.split('\n', 1)[1].rsplit('```', 1)[0]
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError('A JSON object is required')
    return value

def filter_low_evidence(record):
    if set(record.schema.get('disabled_dimensions', [])) & {'CC', 'ES'}:
        return []
    deleted = [t for t in record.triples if t.cc_score < 0.5 and t.es_score <= 0.8]
    record.triples = [t for t in record.triples if t not in deleted]
    return deleted

def revision_mode(record):
    disabled = set(record.schema.get('disabled_dimensions', []))
    if 'ES' not in disabled and any((t.es_score < 0.6 for t in record.triples)):
        return 'precision'
    if 'EV' not in disabled and any((t.ev_score < 0.5 for t in record.triples)):
        return 'normalization'
    return None

def state_changes(before, after):
    previous = {t['tid']: t for t in before}
    current = {t['tid']: t for t in after}
    fields = ('head', 'relation', 'tail', 'head_type')
    return dict(deleted=[t for t in before if t['tid'] not in current], added=[t for t in after if t['tid'] not in previous], modified=[dict(before=previous[t['tid']], after=t) for t in after if t['tid'] in previous and any((t.get(k) != previous[t['tid']].get(k) for k in fields))])

class MCTRA:

    def __init__(self, llm_client, schema, demonstrations, nli=None, max_iterations=9, variant='full', demonstration_count=6):
        if demonstration_count not in {3, 6, 9} or len(demonstrations) != demonstration_count:
            raise ValueError('Demonstration count must match the selected K in {3, 6, 9}')
        if any((not isinstance(d, dict) or not isinstance(d.get('text'), str) or (not isinstance(d.get('triples'), list)) for d in demonstrations)):
            raise ValueError('Each demonstration requires text and a triples list')
        if not schema.get('relation_types'):
            raise ValueError('An explicit training-derived relation schema is required')
        if variant not in {'full', 'A1', 'A2', 'A3', 'M1', 'M2', 'M3', 'M4', 'M5'}:
            raise ValueError('Unknown experiment variant')
        self.variant = variant
        self.disabled = {'M1': {'EV'}, 'M2': {'RV'}, 'M3': {'ES'}, 'M4': {'CC'}, 'M5': {'CF'}}.get(variant, set())
        self.guidance = variant not in {'A1', 'A2', 'A3'}
        self.llm_client = llm_client
        self.nli = nli or nli_predict_batch
        self.schema = dict(schema, few_shot=demonstrations, disabled_dimensions=sorted(self.disabled), reliability_guidance=self.guidance)
        self.max_iterations = max_iterations
        self.events = []
        self.trajectory = []

    def log(self, action, args, observation, decision='', rationale=''):
        self.trajectory.append(dict(think=rationale, action=action, args=args, observation=observation, score=dict(self._record.vg_dtr), decision=decision, timestamp=datetime.now(timezone.utc).isoformat()))

    def analyze_images(self, paths):
        content = [{'type': 'text', 'text': 'Describe the named entities, visible text, events, and context in these images. Mark uncertain identities as unidentified.'}]
        for path in paths:
            file = Path(path)
            mime = mimetypes.guess_type(file.name)[0] or 'image/jpeg'
            data = base64.b64encode(file.read_bytes()).decode('ascii')
            content.append({'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{data}'}})
        response = self.llm_client.client.chat.completions.create(model=self.llm_client.model, messages=[{'role': 'user', 'content': content}], temperature=0.1, max_tokens=512)
        description = response.choices[0].message.content
        if not description or not description.strip():
            raise ValueError('Image analysis returned an empty description')
        return description

    def audit(self):
        if not self.guidance:
            self._record.vg_dtr = {}
            self.last_assessment = [asdict(t) for t in self._record.triples]
            self.last_assessment_quality = {}
            return
        auto_quality_audit(self._record, self.nli, self.llm_client, disabled=self.disabled)
        self.last_assessment = [dict(asdict(t), ev=t.ev_score, rv=t.rv_score, es=t.es_score, cc=t.cc_score) for t in self._record.triples]
        self.last_assessment_quality = dict(self._record.vg_dtr)
        removed = filter_low_evidence(self._record)
        if removed:
            remaining = self._record.triples
            q = self._record.vg_dtr
            for name, field in [('EV', 'ev_score'), ('RV', 'rv_score'), ('ES', 'es_score')]:
                q[name] = round(sum((getattr(t, field) for t in remaining)) / len(remaining), 3) if remaining else 1.0
            q['CF'] = compute_cf(remaining) if self._record.image_description and 'CF' not in self.disabled else 1.0
            q['composite'] = self.active_composite(q)
        if removed:
            self.events.append(dict(event='filter', sample_id=self._record.sample_id, stage='conditional_filter', applied_edits=dict(deleted=[asdict(t) for t in removed], added=[], modified=[]), quality_before=self.last_assessment_quality, quality_after=dict(self._record.vg_dtr)))
        self.log('quality_audit', {}, {'removed': [asdict(t) for t in removed], 'cc_assessment': self._record.cc_assessment, 'triples': [asdict(t) for t in self._record.triples]})
        ids = [t.tid for t in self._record.triples if t.cc_score < 0.5 and t.es_score > 0.8] if not self.disabled & {'CC', 'ES'} else []
        if ids and self._record.image_description:
            observation = create_investigate_conflict_tool(self, self.nli).execute({'suspect_tids': ids})
            self.log('investigate_conflict', {'suspect_tids': ids}, observation.data)

    def active_composite(self, quality):
        names = {'EV', 'RV', 'ES', 'CC', 'CF'} if self._record.image_description else {'EV', 'RV', 'ES'}
        values = [quality[n] for n in sorted(names - self.disabled)]
        import math
        return round(math.prod(values) ** (1 / len(values)), 3) if values else 1.0

    def visible_triples(self):
        hidden = {n.lower() + '_score' for n in self.disabled}
        if not self.guidance:
            hidden |= {'ev_score', 'rv_score', 'es_score', 'cc_score', 'status_tag'}
        return [{k: v for k, v in asdict(t).items() if k not in hidden} for t in self._record.triples]

    def run(self, sample):
        self.trajectory = []
        self.events = []
        self._record = AgentRecord(raw_text=str(sample['text']), schema=self.schema, sample_id=str(sample.get('sample_id', 'sample')))
        paths = sample.get('image_paths', [])
        if not paths and sample.get('image_path'):
            paths = [sample['image_path']]
        parsed, extracted, mandatory_count = (False, False, 0)
        previous, stagnant = (None, 0)
        self.fixed_revisions = 0
        for step in range(self.max_iterations):
            context = {'text': self._record.raw_text, 'has_images': bool(paths), 'parsed': parsed, 'extracted': extracted, 'image_description': self._record.image_description, 'triples': self.visible_triples(), 'quality': {k: v for k, v in self._record.vg_dtr.items() if k not in self.disabled}, 'conflict_report': self._record.conflict_report, 'consider_finish': stagnant >= 2}
            if self.variant in {'A1', 'A2'}:
                if not parsed:
                    choice = dict(action='parse_text', args={})
                elif paths and (not self._record.image_description):
                    choice = dict(action='analyze_image', args={})
                elif not extracted:
                    choice = dict(action='extract_triples', args={})
                elif self.variant == 'A2' and self.fixed_revisions == 0 and self._record.triples:
                    choice = dict(action='revise', args=dict(hints='mode=unconditional', targets=[t.tid for t in self._record.triples]))
                else:
                    choice = dict(action='finish', args={})
            else:
                system = controller_prompt(self.disabled) if self.guidance else 'You extract text-anchored relation triples with available image context. Choose parse_text, analyze_image, extract_triples, revise, or finish. Return JSON action, args and rationale. Revision requires targets as candidate IDs and hints mode=autonomous. Use source evidence and the relation schema; stop when no useful edit remains.'
                choice = decode_object(self.llm_client.chat(json.dumps(context), system=system, temperature=0, max_tokens=2048))
            action, args = (choice.get('action'), choice.get('args', {}))
            if not isinstance(args, dict):
                raise ValueError('Action args must be an object')
            rationale = str(choice.get('rationale', ''))
            forced = False
            if action == 'finish':
                if not extracted:
                    self.log(action, args, 'Initial extraction required', 'blocked', rationale)
                    continue
                mode = revision_mode(self._record) if self.guidance else None
                if mode and mandatory_count < 2:
                    target_ids = [t.tid for t in self._record.triples if (t.es_score < 0.6 if mode == 'precision' else t.ev_score < 0.5)]
                    action, args, forced = ('revise', {'hints': 'mode=' + mode, 'targets': target_ids}, True)
                    self.log('finish', {}, mode, 'blocked', rationale)
                else:
                    self.log(action, args, 'Current candidates returned', 'finished', rationale)
                    break
            if action == 'parse_text':
                parsed = True
                self.log(action, args, self._record.raw_text, rationale=rationale)
            elif action == 'analyze_image':
                if not paths:
                    self.log(action, args, 'No images available')
                    continue
                self._record.image_description = self.analyze_images(paths)
                self.log(action, args, self._record.image_description, rationale=rationale)
            elif action in {'extract_triples', 'revise'}:
                if not parsed or (paths and (not self._record.image_description)):
                    self.log(action, args, 'Parse text and analyze available images first', 'blocked')
                    continue
                if action == 'extract_triples' and extracted:
                    raise ValueError('Initial extraction cannot replace the current state')
                if action == 'revise' and (not extracted):
                    raise ValueError('Revision requires an extracted candidate set')
                before = [asdict(t) for t in self._record.triples]
                observation = _extract_initial(self, '') if action == 'extract_triples' else _extract_revise(self, str(args.get('hints', 'mode=autonomous')), target_ids=args.get('targets'))
                if not observation.success:
                    raise RuntimeError(observation.summary)
                extracted = True
                prior = {t['tid']: t for t in before}
                changed = [t for t in self._record.triples if t.tid not in prior or any((getattr(t, key) != prior[t.tid][key] for key in ('head', 'relation', 'tail', 'head_type')))]
                changed_ids = {t.tid for t in changed}
                refine_entities(changed, self._record.raw_text)
                verify_direction(changed, self.schema, self._record.raw_text)
                kept_ids = {t.tid for t in filter_unrelated_pairs(changed, self._record.raw_text, max_distance=2)}
                self._record.triples = [t for t in self._record.triples if t.tid not in changed_ids or t.tid in kept_ids]
                after_processing = [asdict(t) for t in self._record.triples]
                self.log(action, args, {'before': before, 'after': [asdict(t) for t in self._record.triples], 'edits': observation.data.get('patch'), 'mode': observation.data.get('mode'), 'targets': observation.data.get('targets')}, rationale=rationale)
                update_index = len(self.trajectory) - 1
                self.audit()
                self.trajectory[update_index]['observation']['quality_before'] = dict(context['quality'])
                self.trajectory[update_index]['observation']['quality_after'] = dict(self._record.vg_dtr)
                scored = [dict(asdict(t), ev=t.ev_score, rv=t.rv_score, es=t.es_score, cc=t.cc_score) for t in self._record.triples]
                if action == 'extract_triples':
                    self.events.append(dict(event='initial_candidates', sample_id=self._record.sample_id, first_assess_scored=self.last_assessment, vg_dtr_after=self.last_assessment_quality))
                else:
                    after_patch = observation.data.get('triples', [])
                    phases = dict(patch=state_changes(before, after_patch), postprocessing=state_changes(after_patch, after_processing), filtering=state_changes(after_processing, scored))
                    edits = phases['patch']
                    self.events.append(dict(event='revise', sample_id=self._record.sample_id, forced=forced, revise_mode=observation.data.get('mode'), force_reason=('ES<0.6' if observation.data.get('mode') == 'precision' else 'EV<0.5') if forced else '', s_before=before, s_after_tool=observation.data.get('triples'), revise_prompt=observation.data.get('prompt'), revise_patch=observation.data.get('patch'), relation_schema=self._record.schema['relation_types'], P_problem_tids=observation.data.get('targets', []), C_confirmed_tids=observation.data.get('confirmed', []), applied_edits=edits, phase_edits=phases, net_changes=state_changes(before, scored), vg_dtr_after=dict(self._record.vg_dtr)))
                if action == 'revise' and self.variant == 'A2':
                    self.fixed_revisions += 1
                current = self._record.vg_dtr.get('composite', 1.0)
                stagnant = stagnant + 1 if previous is not None and current - previous < 0.01 else 0
                previous = current
                if forced:
                    mandatory_count += 1
                if mandatory_count >= 2:
                    break
            elif action == 'investigate_conflict':
                if self.disabled & {'CC', 'ES'}:
                    self.log(action, args, 'The required assessment condition is unavailable', 'blocked')
                    continue
                ids = [t.tid for t in self._record.triples if t.cc_score < 0.5 and t.es_score > 0.8] if not self.disabled & {'CC', 'ES'} else []
                observation = create_investigate_conflict_tool(self, self.nli).execute({'suspect_tids': ids})
                self.log(action, {'suspect_tids': ids}, observation.data, rationale=rationale)
            else:
                raise ValueError(f'Unsupported action: {action}')
        if not extracted:
            raise RuntimeError('Iteration budget exhausted before extraction')
        if not self.trajectory or self.trajectory[-1]['decision'] != 'finished':
            self.log('terminate', {}, {'mandatory_revisions': mandatory_count}, 'budget_exhausted')
        self.events.append(dict(event='finish', sample_id=self._record.sample_id, final_triples=[asdict(t) for t in self._record.triples], vg_dtr_final=dict(self._record.vg_dtr)))
        result = {'events': self.events, 'sample_id': self._record.sample_id, 'triples': [asdict(t) for t in self._record.triples], 'quality': self._record.vg_dtr, 'trajectory': self.trajectory}
        return result
