"""Extract and verify decision evidence in fund commentary."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FIELDS = ('event', 'expectation', 'action')
REVIEW_FIELDS = ('implemented_by_fund', 'same_context', 'supported_link')


@dataclass(frozen=True)
class Span:
    text: str
    start: int
    end: int


def passages(text, max_chars=8000):
    """Yield paragraph windows with source offsets and one-paragraph overlap.

    An unusually long paragraph is emitted whole to preserve evidence.
    """
    paragraphs = list(re.finditer(r'\S[\s\S]*?(?=\r?\n[ \t]*\r?\n|\Z)', text))
    first = 0
    while first < len(paragraphs):
        last = first + 1
        start = paragraphs[first].start()
        while last < len(paragraphs) and paragraphs[last].end() - start <= max_chars:
            last += 1
        yield start, text[start:paragraphs[last - 1].end()]
        if last == len(paragraphs):
            break
        first = max(first + 1, last - 1)


def exact_span(haystack, quote, offset=0):
    if not isinstance(quote, str) or not quote.strip() or quote != quote.strip():
        raise ValueError('Evidence must be a nonempty quote without leading or trailing space')
    start = haystack.find(quote)
    if start < 0:
        raise ValueError('Evidence is missing from the source or excerpt')
    if haystack.find(quote, start + 1) >= 0:
        raise ValueError('Evidence has multiple possible source locations')
    return Span(quote, offset + start, offset + start + len(quote))


def ground_candidate(source, offset, candidate):
    if not isinstance(candidate, dict) or set(candidate) != {'excerpt', *FIELDS}:
        raise ValueError('Expected one excerpt and three evidence fields')
    excerpt = exact_span(source, candidate['excerpt'], offset)
    evidence = {field: exact_span(excerpt.text, candidate[field], excerpt.start) for field in FIELDS}
    if len({span.text.casefold() for span in evidence.values()}) != len(FIELDS):
        raise ValueError('Evidence quotes must be distinct')
    ordered = sorted(evidence.values(), key=lambda span: span.start)
    if any(left.end > right.start for left, right in zip(ordered, ordered[1:])):
        raise ValueError('Evidence spans overlap')
    return {'excerpt': asdict(excerpt), **{key: asdict(span) for key, span in evidence.items()}}


def process(text, candidates_for, review):
    """Return unique grounded candidates, accepted decisions, and audit events."""
    result = {'grounded_candidates': [], 'accepted': [], 'audit': []}
    seen = set()
    for offset, source in passages(text):
        for candidate in candidates_for(source):
            try:
                grounded = ground_candidate(source, offset, candidate)
            except ValueError as error:
                result['audit'].append({'stage': 'grounding', 'reason': str(error), 'window_start': offset})
                continue
            key = tuple((grounded[f]['start'], grounded[f]['end']) for f in FIELDS)
            if key in seen:
                result['audit'].append({'stage': 'deduplication', 'reason': 'Repeated evidence spans', 'window_start': offset})
                continue
            seen.add(key)
            result['grounded_candidates'].append(grounded)
            verdict = review(source, candidate)
            if (
                not isinstance(verdict, dict)
                or set(verdict) != {*REVIEW_FIELDS, 'reason'}
                or any(type(verdict.get(field)) is not bool for field in REVIEW_FIELDS)
                or not isinstance(verdict.get('reason'), str)
            ):
                raise ValueError('Expected a review with three boolean findings and a text reason')
            if all(verdict[field] for field in REVIEW_FIELDS):
                result['accepted'].append(grounded)
            else:
                result['audit'].append({'stage': 'review', 'evidence': grounded, **verdict})
    return result


def signature(record):
    return tuple(record[field]['text'] for field in FIELDS)


def score(expected, actual):
    """Micro-average exact triple matches within each document."""
    tp = fp = fn = 0
    for truth, predictions in zip(expected, actual):
        # Count repeats as extra predictions rather than collapsing to sets.
        gold, predicted = Counter(truth), Counter(predictions)
        tp += sum((gold & predicted).values())
        fp += sum((predicted - gold).values())
        fn += sum((gold - predicted).values())
    return {
        'true_positives': tp, 'false_positives': fp, 'false_negatives': fn,
        'precision': tp / (tp + fp) if tp + fp else None,
        'recall': tp / (tp + fn) if tp + fn else None,
        'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None,
    }


def replay_demo():
    examples = json.loads((ROOT / 'examples' / 'synthetic_cases.json').read_text(encoding='utf-8'))
    expected, before, after, results = [], [], [], []
    for case in examples:
        candidates = case['candidates']

        def select(source):
            return [entry['candidate'] for entry in candidates if entry['candidate']['excerpt'] in source]

        def review(source, candidate):
            return next(entry['review'] for entry in candidates if entry['candidate'] == candidate)

        result = process(case['text'], select, review)
        expected.append([tuple(row[field] for field in FIELDS) for row in case['expected']])
        before.append([signature(row) for row in result['grounded_candidates']])
        after.append([signature(row) for row in result['accepted']])
        results.append({'case': case['id'], **result})
    return {
        'mode': 'synthetic_replay', 'documents': len(examples),
        'after_grounding': score(expected, before),
        'after_review': score(expected, after), 'results': results,
    }


def object_schema(properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}


def extract_live(text, model):
    """Run both LLM stages. The caller chooses the model and supplies credentials."""
    try:
        from openai import OpenAI
    except ImportError as error:
        raise ValueError('Install the optional OpenAI client to run live extraction') from error
    client = OpenAI()
    strings = {field: {'type': 'string'} for field in ('excerpt', *FIELDS)}
    candidate_schema = object_schema({'candidates': {'type': 'array', 'items': object_schema(strings)}})
    findings = {field: {'type': 'boolean'} for field in REVIEW_FIELDS}
    review_schema = object_schema({**findings, 'reason': {'type': 'string'}})
    extraction_prompt = (ROOT / 'prompts' / 'extract.txt').read_text(encoding='utf-8')
    review_prompt = (ROOT / 'prompts' / 'review.txt').read_text(encoding='utf-8')

    def ask(name, instructions, inputs, schema):
        response = client.responses.create(
            model=model, instructions=instructions, input=json.dumps(inputs, ensure_ascii=False),
            store=False, text={'format': {'type': 'json_schema', 'name': name, 'schema': schema, 'strict': True}},
        )
        if response.status != 'completed' or not response.output_text:
            raise ValueError('The model did not return a complete structured response for ' + name)
        return json.loads(response.output_text)

    def select(source):
        return ask('candidates', extraction_prompt, {'source': source}, candidate_schema)['candidates']

    def review(source, candidate):
        return ask('review', review_prompt, {'source': source, 'candidate': candidate}, review_schema)

    return {'mode': 'live', 'model': model, **process(text, select, review)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    demo = sub.add_parser('demo', help='Replay synthetic fixture outputs without a network connection')
    demo.add_argument('--summary', action='store_true', help='Print metrics without individual audit records')
    extract = sub.add_parser('extract', help='Extract from UTF-8 fund commentary with an LLM')
    extract.add_argument('input', type=Path)
    extract.add_argument('--model', required=True, help='Responses API model that supports structured output')
    args = parser.parse_args()
    if args.command == 'demo':
        result = replay_demo()
        if args.summary:
            del result['results']
    else:
        try:
            # Preserve newline characters so offsets address the original decoded input.
            text = args.input.read_bytes().decode('utf-8')
            result = extract_live(text, args.model)
        except (ValueError, OSError) as error:
            parser.exit(1, f'Extraction could not complete: {error}\n')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
