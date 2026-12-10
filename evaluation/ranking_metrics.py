"""MRR and nDCG@k from a saved verified-benchmark checkpoint (no model calls).

Relevance is mechanical, as in `verified_benchmark.fact_recall`: a candidate is relevant when a normalised reference fact is a
substring of its normalised text, and only candidates of the question's drug count. nDCG gain = number of reference facts a
candidate newly covers. IDCG places every coverable fact at rank 1, an upper bound, so the reported nDCG is a lower bound.

    python -m evaluation.ranking_metrics \
        --checkpoint benchmarks/verified-full-coverage-fresh240-20261020/checkpoint.json \
        --questions evaluation/fresh-240-20260928/questions.json
"""
import argparse
import json
import math
import statistics

from evaluation.verified_benchmark import normalize, source_records


def per_question(question, row, k):
    facts = [normalize(f) for f in question.get('reference_facts', [])]
    if not facts:
        return None
    drug = normalize(question.get('drug') or '')
    texts = []
    for c in source_records(row['trace'], True):
        owner = normalize(str(c.get('drug') or c.get('metadata', {}).get('drug_name', '')))
        texts.append(normalize(c.get('text', '')) if not drug or owner == drug else '')
    rank = next((i + 1 for i, t in enumerate(texts) if any(f in t for f in facts)), None)
    covered, dcg = set(), 0.0
    for i, t in enumerate(texts[:k]):
        new = {f for f in facts if f in t} - covered
        covered |= new
        dcg += len(new) / math.log2(i + 2)
    idcg = len({f for f in facts if any(f in t for t in texts)})
    return {'rr': 1 / rank if rank else 0.0, 'ndcg': dcg / idcg if idcg else 0.0, 'rank': rank}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--questions', required=True)
    p.add_argument('--k', type=int, default=10)
    a = p.parse_args()
    questions = json.load(open(a.questions))
    questions = {q['id']: q for q in (questions['questions'] if isinstance(questions, dict) else questions)}
    rows = json.load(open(a.checkpoint))['rows']
    scored = [m for qid, r in rows.items() if (m := per_question(questions[qid], r, a.k)) is not None]
    print(json.dumps({'questions': len(scored), 'mrr': statistics.mean(m['rr'] for m in scored),
                      f'ndcg_at_{a.k}': statistics.mean(m['ndcg'] for m in scored),
                      'first_relevant_at_rank_1': sum(m['rank'] == 1 for m in scored)}, indent=2))


if __name__ == '__main__':
    main()
