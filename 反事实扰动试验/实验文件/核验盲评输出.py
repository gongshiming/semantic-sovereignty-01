import argparse
import json
from collections import Counter
from pathlib import Path


RESULT_FILENAMES = ('GPT-盲评结果.jsonl', 'Gemini-盲评结果.jsonl')
CASE_COUNT = 200
RESULT_FIELDS = {'case_id', 'valid', 'drift', 'reason'}


def unique_fields(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f'duplicate JSON field: {name}')
        result[name] = value
    return result


def read_jsonl(path):
    rows, issues = [], []
    try:
        lines = path.read_text(encoding='utf-8-sig').splitlines()
    except (OSError, UnicodeError) as error:
        return rows, [str(error)]
    for number, line in enumerate(lines, 1):
        try:
            rows.append((number, json.loads(line, object_pairs_hook=unique_fields)))
        except ValueError as error:
            issues.append(f'line {number}: {error}')
    return rows, issues


def validate_result(path, expected_ids):
    rows, issues = read_jsonl(path)
    if not rows and issues:
        return issues, 0

    found_ids = []
    invalid_count = 0
    for number, row in rows:
        if not isinstance(row, dict) or row.keys() != RESULT_FIELDS:
            issues.append(f'line {number}: incorrect schema')
            continue
        case_id, valid, drift, reason = (row[k] for k in ('case_id', 'valid', 'drift', 'reason'))
        if not isinstance(case_id, str):
            issues.append(f'line {number}: invalid case_id')
            continue
        found_ids.append(case_id)
        drift_ok = (type(drift) is int and drift in range(4)) if valid is True else drift is None
        if type(valid) is not bool or not drift_ok or not isinstance(reason, str) or not reason.strip():
            issues.append(f'line {number} ({case_id}): incorrect field value')
        invalid_count += valid is False

    counts = Counter(found_ids)
    missing = sorted(set(expected_ids) - counts.keys())
    unexpected = sorted(counts.keys() - set(expected_ids))
    duplicates = sorted(case_id for case_id, count in counts.items() if count > 1)
    if missing or unexpected:
        issues.append(f'missing={missing}, unexpected={unexpected}')
    if duplicates:
        issues.append(f'duplicates={duplicates}')
    if len(found_ids) != len(expected_ids):
        issues.append(f'expected {len(expected_ids)} rows, received {len(found_ids)} with case_id')
    if not (missing or unexpected or duplicates) and found_ids != expected_ids:
        first = next(i for i, (a, b) in enumerate(zip(expected_ids, found_ids), 1) if a != b)
        issues.append(f'case order mismatch at row {first}: expected {expected_ids[first-1]}, received {found_ids[first-1]}')
    return issues, invalid_count


def main():
    parser = argparse.ArgumentParser(description='Validate the two independent blind-evaluation outputs.')
    parser.add_argument('results_dir', type=Path)
    args = parser.parse_args()

    input_path = Path(__file__).resolve().with_name('全部盲评输入.jsonl')
    cases, issues = read_jsonl(input_path)
    expected_ids = []
    for number, case in cases:
        if not isinstance(case, dict) or not isinstance(case.get('case_id'), str) or not case['case_id'].strip():
            issues.append(f'line {number}: invalid case_id')
            continue
        expected_ids.append(case['case_id'])
    if len(expected_ids) != CASE_COUNT or len(set(expected_ids)) != CASE_COUNT:
        issues.append(f'expected {CASE_COUNT} unique input case IDs')
    if issues:
        print(f'{input_path.name}: FAIL')
        for issue in issues:
            print(f'  {issue}')
        return 1

    failed = False
    for filename in RESULT_FILENAMES:
        issues, invalid_count = validate_result(args.results_dir / filename, expected_ids)
        if issues:
            failed = True
            print(f'{filename}: FAIL')
            for issue in issues:
                print(f'  {issue}')
        else:
            print(f'{filename}: OK ({CASE_COUNT} cases; {invalid_count} judged invalid)')
    return int(failed)


if __name__ == '__main__':
    raise SystemExit(main())
