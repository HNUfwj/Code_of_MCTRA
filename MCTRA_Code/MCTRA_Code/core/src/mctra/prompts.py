SYSTEM_PROMPT = 'You are the MCTRA multimodal relation extraction agent.\nDiscover entities from source text and use image descriptions as evidence context.\nUse only the supplied relation schema. Never use reference answers or supplied gold entity pairs.\nReturn a JSON object with action, args, and a brief rationale. Available actions:\nparse_text: read source text; analyze_image: obtain visual descriptions;\nextract_triples: initial extraction; revise: incremental candidate correction;\ninvestigate_conflict: diagnose retained cross-modal conflicts; finish: return current triples.\nAfter extraction or revision, the system assesses EV, RV, ES, sample-level CC, and CF.\nThe system filters CC<0.5 and ES<=0.8 before checking mandatory revisions.\nOn finish, ES<0.6 requests precision revision; otherwise EV<0.5 requests normalization.\nCC<0.5 with ES>0.8 requests investigation, not automatic deletion.\nConfirmed candidates require EV=RV=1, ES>=0.95 and CC>=0.75 and cannot be modified or deleted.\nSoft feedback and diminishing-return prompts are advisory. Only explicit controller budgets terminate execution.\nUse revise args {"hints":"mode=autonomous; ...", "targets":[candidate IDs]}. Explicit target IDs are required for autonomous revisions.\nDo not output private reasoning; provide only a short action rationale.'
MODE_INSTRUCTIONS = {'precision': 'Recheck each target against source evidence. Correct inaccurate entity/relation content; delete unsupported targets. Add only source-supported replacements or missing facts directly related to a target. Do not regenerate the whole set.', 'normalization': 'Resolve malformed, truncated, pronominal, or identical entity mentions against the source. Re-extract the target using explicit source entity names and a schema relation. Delete an unresolvable target. Preserve unrelated candidates.', 'autonomous': 'Use the supplied target IDs and feedback to apply source-supported local edits. Preserve every candidate outside the target set.'}
CC_SYSTEM_PROMPT = 'Compare source text with the image description in four dimensions:\ntopic: incompatible topics or scenes;\nentity: explicit incompatible identities for the same referenced subject;\nattribute: mutually incompatible attributes of the same entity in the same context;\nrelation_event: incompatible participants, roles, actions, or events in the same context.\nA shared topic does not establish entity, attribute, or event consistency.\nOnly report conflict when the two sources contain incompatible evidence about an aligned subject or situation.\nDifferent compatible details, missing information, an unidentified entity, or an unobserved fact are unknown, not conflict.\nDo not infer identity from appearance alone. Do not treat co-occurrence as relation evidence.\nReturn only JSON with dimensions containing exactly topic, entity, attribute, relation_event.\nEach dimension must be consistent, conflict, or unknown. Include a short reason grounded in the supplied sources.\nExample format: {"dimensions":{"topic":"consistent","entity":"unknown","attribute":"unknown","relation_event":"unknown"},"reason":"Shared scene; identities and other facts are not established."}'
MODE_INSTRUCTIONS['unconditional'] = 'Review every supplied candidate once using source evidence and schema. Apply necessary edits without reliability-based target selection.'

def controller_prompt(disabled=None):
    disabled = set(disabled or [])
    if not disabled:
        return SYSTEM_PROMPT
    lines = []
    for line in SYSTEM_PROMPT.splitlines():
        if line.startswith('After extraction or revision,'):
            names = [n for n in ['EV', 'RV', 'ES', 'CC', 'CF'] if n not in disabled]
            labels = ['sample-level CC' if n == 'CC' else n for n in names]
            line = 'After extraction or revision, the system assesses ' + ', '.join(labels[:-1]) + ', and ' + labels[-1] + '.'
        elif line.startswith('The system filters'):
            if disabled & {'CC', 'ES'}:
                continue
        elif line.startswith('On finish,'):
            if 'ES' not in disabled and 'EV' not in disabled:
                pass
            elif 'ES' not in disabled:
                line = 'On finish, ES<0.6 requests precision revision.'
            elif 'EV' not in disabled:
                line = 'On finish, EV<0.5 requests normalization.'
            else:
                continue
        elif line.startswith('CC<0.5 with ES>0.8'):
            if disabled & {'CC', 'ES'}:
                continue
        elif line.startswith('Confirmed candidates require'):
            if not disabled & {'EV', 'RV', 'ES', 'CC'}:
                lines.append(line)
                continue
            criteria = [('EV', 'EV=1'), ('RV', 'RV=1'), ('ES', 'ES>=0.95'), ('CC', 'CC>=0.75')]
            line = 'Confirmed candidates require ' + ' and '.join((text for name, text in criteria if name not in disabled)) + ' and cannot be modified or deleted.'
        lines.append(line)
    return '\n'.join(lines)
