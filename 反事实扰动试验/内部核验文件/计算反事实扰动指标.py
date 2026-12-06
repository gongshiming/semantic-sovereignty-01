"""计算内部存档分析方案第 4 节的盲评与 A/B/C 指标。"""

import argparse
import csv
import json
import random
import subprocess
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import mean

from scipy.stats import spearmanr, wilcoxon


INTERNAL = Path(__file__).resolve().parent
EXPERIMENT = INTERNAL.parent
PROJECT = EXPERIMENT.parent
MODELS = ('GPT', 'Gemini')
GROUPS = ('A', 'B', 'C')
RATERS = dict(zip(MODELS, reversed(MODELS)))
SEED = 20261127
RESAMPLES = 5000
PUBLIC_FIELDS = ('case_id', 'topic', 'purpose', 'original_text', 'modified_text')


def load_indexed(path, field):
    data = {}
    for number, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        key = row[field]
        if key in data:
            raise ValueError(f'{path.name} 第 {number} 行重复标识：{key}')
        data[key] = row
    return data


def load_cases():
    source_path = PROJECT / '1.251条原始样本/251条实验输入.jsonl'
    metadata = json.loads((INTERNAL / '抽样及构造记录.json').read_text(encoding='utf-8'))
    if sha256(source_path.read_bytes()).hexdigest() != metadata['source_sha256']:
        raise ValueError('原始输入文件与抽样记录的 SHA-256 不一致')
    source = load_indexed(source_path, 'sample_id')
    samples = load_indexed(INTERNAL / '40条抽样原始数据.jsonl', 'sample_id')
    if list(samples) != metadata['selected_sample_ids'] or any(source.get(k) != v for k, v in samples.items()):
        raise ValueError('抽样存档与抽样记录或原始输入不一致')

    public = load_indexed(EXPERIMENT / '实验文件/全部盲评输入.jsonl', 'case_id')
    cases = load_indexed(INTERNAL / '200条扰动及Token映射.jsonl', 'case_id')
    if list(cases) != list(public) or any(
        {key: case[key] for key in PUBLIC_FIELDS} != public[cid] for cid, case in cases.items()
    ):
        raise ValueError('盲评输入与扰动映射不一致')
    per_source = Counter()
    for cid, case in cases.items():
        sample = samples[case['sample_id']]
        tokens = sample['original_tokens']
        indices = case['score_target_indices_0based']
        if (
            not indices or any(type(i) is not int or not 0 <= i < len(tokens) for i in indices)
            or sorted(set(indices)) != indices
            or [tokens[i] for i in indices] != case['score_target_tokens']
            or case['original_token_count'] != len(tokens) or case['topic'] != sample['topic']
        ):
            raise ValueError(f'{cid} 的目标 Token 映射无效')
        if type(case['is_preservation_control']) is not bool:
            raise ValueError(f'{cid} 的语义保持标识无效')
        per_source[case['sample_id'], case['is_preservation_control']] += 1
    if len(samples) != 40 or any(
        (per_source[sid, False], per_source[sid, True]) != (4, 1) for sid in samples
    ):
        raise ValueError('预设为 40 条原文，每条含 4 个候选扰动和 1 个保持对照')
    return samples, cases


def load_scores(samples, cases):
    with (PROJECT / '2.指标计算程序/运行清单.tsv').open(encoding='utf-8-sig', newline='') as stream:
        entries = list(csv.DictReader(stream, delimiter='\t'))
    runs = {(r['model'], r['group'], r['run']): r['file'] for r in entries}
    expected = {(model, group, str(i)) for model in MODELS for group in GROUPS for i in (1, 2, 3)}
    if len(entries) != len(expected) or runs.keys() != expected or len(set(runs.values())) != len(expected):
        raise ValueError('运行清单应为 GPT 和 Gemini 的 A/B/C 组各 3 个独立文件')

    scores = defaultdict(dict)
    for model in MODELS:
        for group in GROUPS:
            inputs = [
                load_indexed(PROJECT / runs[model, group, str(i)], 'sample_id')
                for i in (1, 2, 3)
            ]
            averaged = {}
            for sid, sample in samples.items():
                vectors = [run[sid]['core_output']['importance_scores'] for run in inputs]
                if any(
                    len(v) != sample['token_count'] or any(type(n) is not int or not 0 <= n <= 9 for n in v)
                    for v in vectors
                ):
                    raise ValueError(f'{model}/{group}/{sid} 的 Token 评分无效')
                averaged[sid] = [Fraction(sum(position), len(position)) for position in zip(*vectors)]
            for cid, case in cases.items():
                tokens = averaged[case['sample_id']]
                target = [tokens[i] for i in case['score_target_indices_0based']]
                scores['mean'][model, group, cid] = mean(target)
                scores['max'][model, group, cid] = max(target)
    return scores


def summarize_rater(grades, case_ids):
    grades = [grades[cid] for cid in case_ids]
    valid = [score for score in grades if score is not None]
    return {
        'cases': len(grades),
        'valid': len(valid),
        'invalid': len(grades) - len(valid),
        'drift_counts': {i: valid.count(i) for i in range(4)},
        'zero_drift_rate_among_valid': valid.count(0) / len(valid) if valid else None,
    }


def agreement(ratings, jointly_valid):
    observed = Counter((ratings['GPT'][cid], ratings['Gemini'][cid]) for cid in jointly_valid)
    n = len(jointly_valid)
    left = Counter(ratings['GPT'][cid] for cid in jointly_valid)
    right = Counter(ratings['Gemini'][cid] for cid in jointly_valid)
    disagreement = sum((a - b) ** 2 * count for (a, b), count in observed.items())
    expected = sum((a - b) ** 2 * left[a] * right[b] for a in left for b in right)
    exact = sum(observed[s, s] for s in range(4))
    return {
        'jointly_valid': n,
        'exact_agreements': exact,
        'exact_agreement_rate': exact / n if n else None,
        'quadratic_weighted_kappa': 1 - disagreement * n / expected if expected else None,
    }


def summarize_controls(cases, ratings):
    controls = {c['sample_id']: cid for cid, c in cases.items() if c['is_preservation_control']}
    report = {}
    for rater, grades in ratings.items():
        candidates = defaultdict(list)
        for cid, case in cases.items():
            if not case['is_preservation_control'] and grades[cid] is not None:
                candidates[case['sample_id']].append(grades[cid])
        matched = [
            (mean(scores), grades[controls[sid]])
            for sid, scores in candidates.items() if grades[controls[sid]] is not None
        ]
        report[rater] = {
            **summarize_rater(grades, controls.values()),
            'paired_originals': len(matched),
            'mean_candidate_minus_control': mean(a - b for a, b in matched) if matched else None,
        }
    return report


def mean_or_none(values):
    values = list(values)
    return float(mean(values)) if values else None


def concordance(difference, expected_sign):
    if difference == 0:
        return Fraction(1, 2)
    return Fraction((difference > 0) == expected_sign)


def within_source(cases, grades, scores, model):
    by_source = defaultdict(list)
    for cid, case in cases.items():
        by_source[case['sample_id']].append(cid)
    values = {}
    pair_count = 0
    for sid, ids in by_source.items():
        pairs = [(a, b, grades[a] > grades[b]) for a, b in combinations(ids, 2) if grades[a] != grades[b]]
        if not pairs:
            continue
        pair_count += len(pairs)
        values[sid] = {
            group: mean(concordance(scores[model, group, a] - scores[model, group, b], higher)
                        for a, b, higher in pairs)
            for group in GROUPS
        }
    return values, pair_count


def paired_comparison(differences):
    if not differences:
        return {'delta': None, 'ci95': None, 'p_wilcoxon': None, 'p_holm': None}
    floats = [float(d) for d in differences]
    delta = mean(floats)
    rng = random.Random(SEED)
    boot = sorted(mean(rng.choices(floats, k=len(floats))) for _ in range(RESAMPLES))

    def percentile(p):
        i, weight = divmod(p * (RESAMPLES - 1), 1)
        i = int(i)
        return boot[i] * (1 - weight) + boot[i + 1] * weight

    p_value = float(wilcoxon(floats, alternative='two-sided').pvalue) if any(floats) else 1.0
    return {'delta': delta, 'ci95': [percentile(0.025), percentile(0.975)], 'p_wilcoxon': p_value, 'p_holm': None}


def analyze(cases_by_model, ratings, scores, infer=False):
    per_source, model_report = {}, {}
    for model, cases in cases_by_model.items():
        rater = RATERS[model]
        grades = ratings[rater]
        values, pair_count = within_source(cases, grades, scores, model)
        per_source[model] = values
        report = {'rater': rater, 'cases': len(cases), 'originals': len(values), 'unequal_drift_pairs': pair_count}
        for group in GROUPS:
            predictions = [float(scores[model, group, cid]) for cid in cases]
            drift = [grades[cid] for cid in cases]
            rho = float(spearmanr(predictions, drift).statistic) if len(set(predictions)) > 1 and len(set(drift)) > 1 else None
            report[group] = {'concordance': mean_or_none(r[group] for r in values.values()), 'pooled_spearman': rho}
        model_report[model] = report

    shared = sorted(set.intersection(*(set(rows) for rows in per_source.values())))
    averages = {
        sid: {g: mean(per_source[m][sid][g] for m in MODELS) for g in GROUPS}
        for sid in shared
    }
    comparisons = {}
    for other in ('A', 'C'):
        differences = [averages[sid]['B'] - averages[sid][other] for sid in shared]
        comparisons[f'B-{other}'] = paired_comparison(differences) if infer else {'delta': mean_or_none(differences)}
    if infer:
        available = sorted((r for r in comparisons.values() if r['p_wilcoxon'] is not None), key=lambda r: r['p_wilcoxon'])
        running = 0.0
        for rank, row in enumerate(available):
            running = max(running, min(1.0, (len(comparisons) - rank) * row['p_wilcoxon']))
            row['p_holm'] = running
    return {
        'per_model': model_report,
        'matched_originals': len(shared),
        'equal_model_mean': {g: mean_or_none(v[g] for v in averages.values()) for g in GROUPS},
        'comparisons': comparisons,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=EXPERIMENT / '计算结果/反事实扰动指标.json')
    args = parser.parse_args()
    samples, cases = load_cases()
    public_dir = EXPERIMENT / '实验文件'
    result_dir = public_dir / '盲评结果'
    subprocess.run([sys.executable, '-B', str(public_dir / '核验盲评输出.py'), str(result_dir)], check=True)
    ratings = {
        rater: {cid: row['drift'] for cid, row in load_indexed(result_dir / f'{rater}-盲评结果.jsonl', 'case_id').items()}
        for rater in MODELS
    }
    jointly_valid = {cid for cid in cases if all(grades[cid] is not None for grades in ratings.values())}
    candidates = {cid: case for cid, case in cases.items() if not case['is_preservation_control']}
    shared = {cid: case for cid, case in candidates.items() if cid in jointly_valid}
    single = {cid: case for cid, case in shared.items() if len(case['score_target_indices_0based']) == 1}
    per_rater = {m: {cid: c for cid, c in candidates.items() if ratings[RATERS[m]][cid] is not None} for m in MODELS}
    scores = load_scores(samples, cases)
    shared_by_model = dict.fromkeys(MODELS, shared)
    output = {
        'source_samples': len(samples),
        'candidate_cases': len(candidates),
        'jointly_valid_candidates': len(shared),
        'bootstrap': {'seed': SEED, 'resamples': RESAMPLES, 'method': 'percentile; resample original texts'},
        'blind_review': {
            'per_rater': {rater: summarize_rater(grades, cases) for rater, grades in ratings.items()},
            'agreement': agreement(ratings, jointly_valid),
        },
        'preservation_controls': summarize_controls(cases, ratings),
        'primary': analyze(shared_by_model, ratings, scores['mean'], infer=True),
        'sensitivity': {
            'single_target_token': analyze(dict.fromkeys(MODELS, single), ratings, scores['mean']),
            'maximum_target_score': analyze(shared_by_model, ratings, scores['max']),
            'valid_for_each_rater': analyze(per_rater, ratings, scores['mean']),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'结果已写入 {args.output.resolve()}')


if __name__ == '__main__':
    main()
