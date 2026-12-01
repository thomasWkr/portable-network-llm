"""Score recorded benchmark answers with RAGAS."""
import argparse
import asyncio
from collections import defaultdict
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import statistics
import sys

from scripts.inference.llm_controller import read_questions
from scripts.evaluation.summarize_runs import successful_answers


METRIC_FIELDS = {
    'factual_correctness': ('response', 'reference'),
    'faithfulness': ('user_input', 'response', 'retrieved_contexts'),
    'context_recall': ('user_input', 'reference', 'retrieved_contexts'),
}
MISSING_FIELDS = {
    'response': 'empty_answer',
    'reference': 'missing_reference',
    'retrieved_contexts': 'no_retrieved_context',
}


def reference_answer(gold):
    for field in ('resposta_ideal', 'reference'):
        value = gold.get(field)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def prepare_samples(rows, question_files):
    references = defaultdict(set)
    for path in question_files:
        for question in read_questions(path):
            if reference := reference_answer(question['gold']):
                references[(question['id'], question['question'])].add(reference)

    samples = []
    for row in rows:
        question = row['question'].strip()
        identifier = row.get('question_id')
        matches = references.get((str(identifier), question), ())
        if len(matches) > 1:
            raise ValueError(f'Conflicting reference answers for question {identifier}: {question}')
        reference = next(iter(matches), None) or reference_answer(row.get('gold') or {})

        config = row.get('config') or {}
        contexts = [item['text'] for item in row.get('evidence', [])
                    if isinstance(item.get('text'), str) and item['text'].strip()]
        response = row.get('answer_raw')
        if not isinstance(response, str):
            response = row['answer']
        sample = {
            'experiment_id': row.get('experiment_id'),
            'question_set': row.get('question_set'),
            'question_id': identifier,
            'repeat': row.get('repeat'),
            'equipment_model': row.get('equipment_model'),
            'model': config.get('model_id'),
            'run_label': config.get('run_label'),
            'rag': config.get('rag'),
            'user_input': question,
            'response': response.strip(),
            'reference': reference,
            'retrieved_contexts': contexts,
            'skipped': {},
        }
        for name, fields in METRIC_FIELDS.items():
            missing = [MISSING_FIELDS[field] for field in fields
                       if field in MISSING_FIELDS and not sample[field]]
            if missing:
                sample['skipped'][name] = missing
        samples.append(sample)
    return samples


async def score_samples(samples, model, base_url):
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory
    from ragas.metrics.collections import ContextRecall, FactualCorrectness, Faithfulness

    async with AsyncOpenAI(base_url=base_url, timeout=120) as client:
        judge = llm_factory(model, client=client)
        metrics = {
            'factual_correctness': FactualCorrectness(llm=judge, mode='f1'),
            'faithfulness': Faithfulness(llm=judge),
            'context_recall': ContextRecall(llm=judge),
        }
        for sample in samples:
            sample['scores'] = dict.fromkeys(metrics)
            sample['undefined'] = []
            for name, metric in metrics.items():
                if name in sample['skipped']:
                    continue
                inputs = {field: sample[field] for field in METRIC_FIELDS[name]}
                result = await metric.ascore(**inputs)
                score = float(result.value)
                if math.isfinite(score):
                    sample['scores'][name] = score
                else:
                    sample['undefined'].append(name)


def summarize_scores(samples):
    group_fields = ('experiment_id', 'question_set', 'model', 'run_label', 'rag')
    groups = defaultdict(list)
    for sample in samples:
        groups[tuple(sample[field] for field in group_fields)].append(sample)
    summary = []
    for group, rows in groups.items():
        entry = dict(zip(group_fields, group))
        entry['answers'] = len(rows)
        entry['metrics'] = {}
        for name in METRIC_FIELDS:
            scores = [row['scores'][name] for row in rows if row['scores'][name] is not None]
            entry['metrics'][name] = {
                'mean': statistics.mean(scores) if scores else None,
                'scored': len(scores),
                'skipped': sum(name in row['skipped'] for row in rows),
                'undefined': sum(name in row['undefined'] for row in rows),
            }
        summary.append(entry)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('logs', nargs='+', type=Path, help='Benchmark JSONL logs')
    parser.add_argument('--questions', action='append', default=[], type=Path,
                        help='Reference question file that overrides matching log references (repeatable)')
    parser.add_argument('--repeat', type=int, help='Evaluate only this zero-based repetition')
    parser.add_argument('--limit', type=int, help='Evaluate at most this many answers')
    parser.add_argument('--judge-model', help='Model ID served by an OpenAI-compatible endpoint')
    parser.add_argument('--base-url', help='Override OPENAI_BASE_URL')
    parser.add_argument('--prepare-only', action='store_true', help='Preview inputs and skipped metrics without a judge')
    parser.add_argument('--output', required=True, type=Path, help='Write a JSON report')
    args = parser.parse_args(argv)
    if args.repeat is not None and args.repeat < 0:
        parser.error('--repeat must be nonnegative')
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    if args.output.resolve() in {path.resolve() for path in args.logs + args.questions}:
        parser.error('--output must differ from all input files')
    if not args.prepare_only and not args.judge_model:
        parser.error('--judge-model is required for scoring')
    if not args.prepare_only and not os.environ.get('OPENAI_API_KEY'):
        parser.error('Set OPENAI_API_KEY for the judge endpoint')

    try:
        rows = successful_answers(args.logs, args.repeat)[:args.limit]
        if not rows:
            raise ValueError('No successful, non-warm-up answers match the selection')
        samples = prepare_samples(rows, args.questions)
        report = {'samples': samples}
        if not args.prepare_only:
            if all(len(row['skipped']) == len(METRIC_FIELDS) for row in samples):
                raise ValueError('No applicable metrics. Check references with --questions and inspect --prepare-only.')
            asyncio.run(score_samples(samples, args.judge_model, args.base_url))
            report.update(judge_model=args.judge_model, ragas_version=version('ragas'),
                          summary=summarize_scores(samples))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + '\n',
                               encoding='utf-8')
    except ImportError as exc:
        parser.exit(1, f'Install requirements/requirements-eval.txt ({exc}).\n')
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Evaluation failed: {exc}\n')
    print(f'Wrote {len(samples)} answers to {args.output}', file=sys.stderr)


if __name__ == '__main__':
    main()
