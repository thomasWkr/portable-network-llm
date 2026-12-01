"""Run both benchmark question sets against the Gemini Developer API."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from scripts.inference.llm_controller import DEFAULT_QUESTION_FILES, append_record, make_messages, read_questions


def run_questions(client, model, max_tokens, batches, output):
    incomplete = 0
    for name, questions in batches:
        log = output / name / f'{model}.jsonl'
        usage_log = log.with_suffix('.usage.log')
        pending = {row['id']: row['question'] for row in questions}
        if log.exists():
            with log.open(encoding='utf-8') as handle:
                for line in handle:
                    record = json.loads(line)
                    identifier = record['question_id']
                    if pending.get(identifier) != record['question'] or not record['answer'].strip():
                        raise ValueError(f'{log}: invalid or changed question {identifier}')
                    del pending[identifier]
        print(f'{name}: {len(pending)} questions remaining', flush=True)
        for identifier, question in pending.items():
            prompt = make_messages(question, [], no_rag=True)[0]['content']
            print(f'{name}, question {identifier}: requesting answer', flush=True)
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config={'max_output_tokens': max_tokens},
            )
            candidates = response.candidates or ()
            finish_reason = candidates[0].finish_reason if candidates else None
            reason = getattr(finish_reason, 'value', finish_reason) or 'missing'
            usage = response.usage_metadata
            append_record(usage_log, {
                'question_id': identifier,
                'finish_reason': reason,
                'max_output_tokens': max_tokens,
                'prompt_token_count': usage.prompt_token_count if usage else None,
                'thoughts_token_count': usage.thoughts_token_count if usage else None,
                'candidates_token_count': usage.candidates_token_count if usage else None,
                'total_token_count': usage.total_token_count if usage else None,
            })
            answer = (response.text or '').strip() if finish_reason in ('STOP', 'MAX_TOKENS') else ''
            if not answer:
                incomplete += 1
                print(f'{name}, question {identifier}: skipped incomplete answer '
                      f'(finish reason: {reason})', file=sys.stderr, flush=True)
                continue
            append_record(log, {
                'question_id': identifier,
                'question': question,
                'answer': answer,
                'finish_reason': reason,
            })
            print(f'{name}, question {identifier}: saved (finish reason: {reason})', flush=True)
        print(f'{name}: {log}', flush=True)
        if usage_log.exists():
            print(f'{name}: token usage in {usage_log}', flush=True)
    if incomplete:
        raise ValueError(f'{incomplete} incomplete answers skipped. Rerun to resume.')


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument('--model', default='gemini-3.1-flash-lite', help='Gemini API model ID')
    selection.add_argument('--list-models', action='store_true', help='List models supporting generateContent')
    parser.add_argument('--max-tokens', type=int, default=4096)
    parser.add_argument('--output', type=Path, default=Path('data/runs/gemini'))
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error('--max-tokens must be positive')
    if not args.model or Path(args.model).name != args.model or args.model in ('.', '..'):
        parser.error('--model must be a Gemini API model ID without path components')
    api_key = os.environ.get('GEMINI_API_KEY')
    if not api_key:
        parser.error('Set GEMINI_API_KEY before running')
    try:
        from google import genai
        from google.genai.errors import APIError
    except ImportError:
        parser.error('Install the Gemini SDK with python -m pip install google-genai')

    while True:
        try:
            with genai.Client(api_key=api_key, vertexai=False) as client:
                if args.list_models:
                    for model in client.models.list():
                        if model.name and 'generateContent' in (model.supported_actions or ()):
                            print(model.name.removeprefix('models/'))
                else:
                    batches = [(Path(path).stem, read_questions(path)) for path in DEFAULT_QUESTION_FILES]
                    run_questions(client, args.model, args.max_tokens, batches, args.output)
            return
        except Exception as error:
            if isinstance(error, APIError) and (error.code == 429 or error.status == 'RESOURCE_EXHAUSTED'):
                parser.exit(1, f'{error}\nCheck your Gemini rate limits or quota, then rerun.\n')
            print(f'{error}\nRetrying in 60 seconds.', file=sys.stderr, flush=True)
            time.sleep(60)


if __name__ == '__main__':
    main()
