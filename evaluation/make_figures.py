"""Figures for docs/TECHNICAL_WRITEUP.md. No model calls.

    python -m evaluation.make_figures umap            # Figure 1: sample of the live collection's embeddings   (database)
    python -m evaluation.make_figures chunk-lengths   # Figure 2: lengths of every chunk in the live collection (database)
    python -m evaluation.make_figures metrics         # Figure 3: fresh-240 judge CSVs                          (files)
    python -m evaluation.make_figures latency         # Figure 4: fresh-240 checkpoint traces                   (files)
    python -m evaluation.make_figures all             # all four

Database figures connect like the API (PGVECTOR_DATABASE_URL, or PGHOST/PGUSER/...) and read --collection
(default: $VECTOR_COLLECTION, else the live full-coverage collection). Requires matplotlib, numpy, pandas, psycopg2;
`umap` also needs umap-learn. Output: each PNG plus the CSV it plots, in --out (default figures/).
"""
import argparse
import json
import os
from pathlib import Path

PALETTE = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
MUTED, INK = '#b5b4ad', '#52514e'
RUN = Path('benchmarks/verified-full-coverage-fresh240-20261020')
JUDGES = {'Judge 1 (Nova Lite)': 'evaluation_all.csv', 'Judge 2 (GPT-5.6 Sol)': 'evaluation_all_chatgpt_judge.csv'}
STAGES = ['embedding', 'dense_retrieval', 'lexical_retrieval', 'reranking', 'generation', 'validation_total']
CHUNK_LIMIT_TOKENS = 3000 / 4   # MAX_CHARS / chars-per-token estimate


def pyplot():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'grid.color': '#e6e5e0', 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                         'font.size': 10, 'figure.dpi': 150, 'savefig.bbox': 'tight'})
    return plt


def chunk_lengths(out, run, collection):
    import numpy as np
    import pandas as pd
    from chatbot.database_config import connect_database
    from ingestion.full_coverage import SECTION_HEADERS_EXTRA
    plt = pyplot()
    added_sections = set(SECTION_HEADERS_EXTRA.values())   # sections introduced by full coverage; the rest are base dossier
    with connect_database() as conn, conn.cursor() as cur:
        cur.execute("""SELECT metadata->>'section', length(document) FROM public.drugcentral_chunks
                       WHERE collection = %s""", (collection,))
        rows = cur.fetchall()
    if not rows:
        raise SystemExit(f'No chunks found for collection {collection!r}')
    data = pd.DataFrame(rows, columns=['section', 'chars'])
    data['source'] = np.where(data.section.isin(added_sections), 'full-coverage additions', 'base dossier')
    data['tokens'] = data.chars / 4
    data.to_csv(out / 'chunk_lengths.csv', index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1000, 51)
    for i, (label, group) in enumerate(data.groupby('source')):
        ax.hist(group.tokens.clip(upper=1000), bins=bins, histtype='step', lw=2, color=PALETTE[i],
                label=f'{label} (n={len(group):,})')
    ax.axvline(CHUNK_LIMIT_TOKENS, ls='--', lw=1, color=INK)
    ax.set_yscale('log')
    ax.set(xlabel='Estimated tokens per chunk (clipped at 1,000)', ylabel='Chunks (log scale)')
    ax.legend(frameon=False)
    return fig, 'fig_chunk_lengths.png'


def metrics(out, run):
    import numpy as np
    import pandas as pd
    plt = pyplot()
    rows = []
    for judge, name in JUDGES.items():
        scores = pd.read_csv(run / name).groupby('category').factual_correctness.mean()
        rows += [{'category': c, 'judge': judge, 'factual_correctness': v} for c, v in scores.items()]
    data = pd.DataFrame(rows)
    data.to_csv(out / 'metrics_by_category.csv', index=False)
    table = data.pivot(index='category', columns='judge', values='factual_correctness')[list(JUDGES)]
    y, h = np.arange(len(table)), 0.38
    fig, ax = plt.subplots(figsize=(7, 5))
    for i, judge in enumerate(table.columns):
        ax.barh(y + (i - 0.5) * h, table[judge], height=h - 0.04, color=PALETTE[i], label=judge)
    ax.set(yticks=y, yticklabels=table.index, xlim=(0, 1.05), xlabel='Factual correctness (fraction of 24)')
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2)
    ax.invert_yaxis()
    return fig, 'fig_metrics.png'


def latency(out, run):
    import pandas as pd
    plt = pyplot()
    rows = []
    for qid, row in json.load((run / 'checkpoint.json').open())['rows'].items():
        m = next((o['metrics'] for o in row['trace']['observations'] if isinstance(o, dict) and 'metrics' in o), {})
        rows += [{'question_id': qid, 'stage': s, 'seconds': m.get(s + '_seconds', 0.0)} for s in STAGES]
    data = pd.DataFrame(rows)
    data.to_csv(out / 'stage_latency.csv', index=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([data[data.stage == s].seconds for s in STAGES], vert=False, widths=0.5,
               flierprops=dict(marker='o', ms=3, mfc=PALETTE[0], mec='none', alpha=0.4),
               medianprops=dict(color=PALETTE[1], lw=2), boxprops=dict(color=INK),
               whiskerprops=dict(color=INK), capprops=dict(color=INK))
    ax.set_yticks(range(1, len(STAGES) + 1), [s.replace('_', ' ') for s in STAGES])
    ax.set(xlabel='Seconds per question')
    ax.invert_yaxis()
    return fig, 'fig_latency.png'


def umap_figure(out, run, collection, sample):
    import numpy as np
    import pandas as pd
    import umap
    from chatbot.database_config import connect_database
    plt = pyplot()
    with connect_database() as conn, conn.cursor() as cur:
        cur.execute("""SELECT metadata->>'section', embedding::text FROM public.drugcentral_chunks
                       WHERE collection = %s ORDER BY random() LIMIT %s""", (collection, sample))
        rows = cur.fetchall()
    if not rows:
        raise SystemExit(f'No chunks found for collection {collection!r}')
    sections = pd.Series([r[0] for r in rows], name='section')
    vectors = np.array([json.loads(r[1]) for r in rows], dtype=np.float32)
    xy = umap.UMAP(n_neighbors=30, min_dist=0.1, metric='cosine', random_state=0).fit_transform(vectors)
    top = list(sections.value_counts().index[:7])
    group = sections.where(sections.isin(top), 'other')
    pd.DataFrame({'section': sections, 'group': group, 'x': xy[:, 0], 'y': xy[:, 1]}).to_csv(out / 'umap_points.csv', index=False)
    fig, ax = plt.subplots(figsize=(7, 6))
    for i, g in enumerate(top + ['other']):
        mask = (group == g).to_numpy()
        ax.scatter(xy[mask, 0], xy[mask, 1], s=2, alpha=0.5, lw=0, label=g,
                   color=PALETTE[i] if g != 'other' else MUTED)
    ax.set(xticks=[], yticks=[], title=f'Chunk embeddings (UMAP, cosine; n={len(rows):,})')
    ax.grid(False)
    ax.legend(markerscale=6, frameon=False, fontsize=8, loc='center left', bbox_to_anchor=(1, 0.5))
    return fig, 'fig_umap.png'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('figure', choices=['chunk-lengths', 'metrics', 'latency', 'umap', 'all'])
    p.add_argument('--out', type=Path, default=Path('figures'))
    p.add_argument('--run', type=Path, default=RUN, help='benchmark run directory (Figures 3-4)')
    p.add_argument('--collection', default=os.getenv('VECTOR_COLLECTION', 'drugcentral_full_cohere_v4_1024_20261010'))
    p.add_argument('--sample', type=int, default=20000, help='chunks sampled for UMAP')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    makers = {'chunk-lengths': lambda out, run: chunk_lengths(out, run, a.collection), 'metrics': metrics, 'latency': latency,
              'umap': lambda out, run: umap_figure(out, run, a.collection, a.sample)}
    chosen = [a.figure] if a.figure != 'all' else ['umap', 'chunk-lengths', 'metrics', 'latency']
    for name in chosen:
        fig, filename = makers[name](a.out, a.run)
        fig.savefig(a.out / filename)
        print(a.out / filename)


if __name__ == '__main__':
    main()
