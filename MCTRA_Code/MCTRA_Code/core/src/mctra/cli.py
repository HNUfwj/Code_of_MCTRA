import argparse
import json
import os
from pathlib import Path
from .agent import MCTRA
from .config import load_config
from .tools.llm_client import build_llm_client

def main():
    parser = argparse.ArgumentParser(prog='mctra')
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--schema', required=True, type=Path)
    parser.add_argument('--demonstrations', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--events-dir', type=Path)
    parser.add_argument('--base-url')
    parser.add_argument('--model')
    args = parser.parse_args()
    config = load_config(args.config)
    config['model'] = args.model or config['model']
    config['base_url'] = args.base_url or config['base_url']
    os.environ['MCTRA_NLI_MODEL'] = config['nli_model']
    schema = json.loads(args.schema.read_text(encoding='utf-8'))
    demonstrations = json.loads(args.demonstrations.read_text(encoding='utf-8'))
    client = build_llm_client(dict(base_url=args.base_url or config['base_url'], model=args.model or config['model'], api_key=os.environ.get('MCTRA_API_KEY', 'EMPTY'), temperature=config['fixed_method']['generation_temperature'], max_tokens=config['fixed_method']['generation_max_tokens'], timeout=config['fixed_method']['timeout_seconds']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.resolve() in {args.input.resolve(), args.schema.resolve(), args.demonstrations.resolve(), *([args.config.resolve()] if args.config else [])}:
        raise ValueError('Output cannot overwrite an input file')
    with args.input.open(encoding='utf-8') as source, args.output.open('w', encoding='utf-8') as sink:
        for line in source:
            if not line.strip():
                continue
            sample = json.loads(line)
            sample = {key: sample[key] for key in ('sample_id', 'text', 'image_path', 'image_paths') if key in sample}
            agent = MCTRA(client, schema, demonstrations, max_iterations=config['max_iterations'])
            try:
                result = agent.run(sample)
            except Exception as error:
                result = dict(sample_id=str(sample.get('sample_id', 'unknown')), status='failed', error_type=type(error).__name__, error=str(error), triples=[], quality={}, events=getattr(agent, 'events', []), trajectory=getattr(agent, 'trajectory', []))
                with args.output.with_suffix('.failures.jsonl').open('a', encoding='utf-8') as failures:
                    failures.write(json.dumps(dict(sample_id=result['sample_id'], error_type=result['error_type'], error=result['error'])) + '\n')
            result['run_config'] = config
            sink.write(json.dumps(result, ensure_ascii=False) + '\n')
            sink.flush()
            if args.events_dir:
                import re
                sid = str(result['sample_id'])
                if not re.fullmatch('[A-Za-z0-9_.-]+', sid) or sid in {'.', '..'}:
                    raise ValueError('Sample ID is not a safe directory name')
                event_file = args.events_dir / sid / '_supp' / 'events.jsonl'
                event_file.parent.mkdir(parents=True, exist_ok=True)
                event_file.write_text(''.join((json.dumps(e, ensure_ascii=False) + '\n' for e in result['events'])), encoding='utf-8')
                sample_dir = event_file.parent.parent
                for folder, name, value in [('extract', 'triples.json', result['triples']), ('quality', 'vg_dtr.json', result['quality'])]:
                    target = sample_dir / folder / name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
if __name__ == '__main__':
    main()
