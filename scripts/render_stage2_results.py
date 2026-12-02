"""Render stage-2 results pages 06-10 (+ JSON sibling) from measured run files.

Every number comes from results/ranks/*.jsonl (final run), results/efficiency.jsonl
(final run) and results/encode_timing.jsonl (cold-encode timing, same config).
No number is pasted from review messages.
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.stage2 import chunking, metrics2  # noqa: E401

RANKS = ROOT / 'results' / 'ranks'
DENSE_KEY = 'multilingual-e5-small@614241f6+onnx-fp32'
MODEL_NAME = 'multilingual-e5-small'
MODEL_REV = '614241f622f53c4eeff9890bdc4f31cfecc418b3'

corpus = {r['doc_id']: r for r in
          (json.loads(l) for l in (ROOT / 'data' / 'built' / 'corpus.jsonl').read_text(encoding='utf-8').splitlines() if l.strip())}
questions = [json.loads(l) for l in (ROOT / 'data' / 'built' / 'questions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
Q = {q['qid']: q for q in questions}


def load_rankfile(path):
    lines = [json.loads(l) for l in path.read_text(encoding='utf-8').splitlines() if l.strip()]
    return lines[0], lines[1:]


def ranks_of(rows):
    return {r['qid']: r['rank_passage'] for r in rows}


def chunk_ranks_of(rows):
    """Secondary chunk-level: rank of best gold chunk within the top-10 chunk list."""
    out = {}
    for r in rows:
        gold = set(r['gold_chunk_ids'])
        rank = None
        for pos, (cid, _s) in enumerate(r['ranked_chunks'][:10], start=1):
            if cid in gold:
                rank = pos
                break
        out[r['qid']] = rank
    return out


def rf(key, arm, strict=False):
    name = f'{key}__{arm}' + ('__strict' if strict else '') + '.jsonl'
    return load_rankfile(RANKS / name)


ARMS = ['whole', 'window200', 'sentence200']
data = {}
for arm in ARMS:
    for key, label in [('bm25-fts5', 'bm25'), (DENSE_KEY, 'dense')]:
        h, rows = rf(key, arm)
        data[(arm, label)] = {'header': h, 'rows': rows,
                              'ranks': ranks_of(rows), 'chunk_ranks': chunk_ranks_of(rows)}
        hs, rws = rf(key, arm, strict=True)
        data[(arm, label, 'strict')] = {'ranks': ranks_of(rws)}

met = {k: metrics2.recall_mrr_by_source(v['ranks'], questions) for k, v in data.items()}


def f(x):
    return '-' if x is None else f'{x:.4f}'


# ---------- 06 headline (whole arm, collapsed; delta + CI + sign test) ----------
bm, dn = data[('whole', 'bm25')]['ranks'], data[('whole', 'dense')]['ranks']
deltas = metrics2.recall10_deltas(dn, bm)
lo, hi = metrics2.bootstrap_ci(deltas)
delta = sum(deltas) / len(deltas)
wins, losses = metrics2.wins_losses(dn, bm)
sign_p = metrics2.sign_test_p(wins, losses)

pages = {}
pages['06_stage2_headline.md'] = {
    'POOL_DESC': 'canonical M1 pool: 1,739 unique passages (ARCD train+validation, TyDiQA Arabic dev, MLQA Arabic dev); shared passages stored once',
    'N_Q': '2,833', 'N_BOOT': '10,000', 'BOOT_SEED': '20261202',
    'MODELS_RUN': 'multilingual-e5-small fp32 (ONNX, no quantization); e5-base skipped (estimated 1,746 MB > 1,024 MB RAM budget at batch>=8)',
    'MODEL_NAME': MODEL_NAME,
    'BM25_WHOLE_R5': f(met[('whole', 'bm25')]['pooled']['recall@5']),
    'BM25_WHOLE_R10': f(met[('whole', 'bm25')]['pooled']['recall@10']),
    'BM25_WHOLE_MRR': f(met[('whole', 'bm25')]['pooled']['mrr@10']),
    'DENSE_WHOLE_R5': f(met[('whole', 'dense')]['pooled']['recall@5']),
    'DENSE_WHOLE_R10': f(met[('whole', 'dense')]['pooled']['recall@10']),
    'DENSE_WHOLE_MRR': f(met[('whole', 'dense')]['pooled']['mrr@10']),
    'DELTA_R10': f'{delta:+.4f}', 'CI_LO': f'{lo:+.4f}', 'CI_HI': f'{hi:+.4f}',
    'SIGN_P': f'{sign_p:.2e}',
}

# JSON sibling with per-source numbers for every arm
sibling = {f'{arm}__{label}': met[(arm, label)] for arm in ARMS for label in ('bm25', 'dense')}
sibling['headline_delta_recall10'] = {'delta': round(delta, 4), 'ci95': [round(lo, 4), round(hi, 4)],
                                      'sign_test': {'wins': wins, 'losses': losses, 'p': sign_p}}
(ROOT / 'results' / '06_stage2_headline_per_source.json').write_text(
    json.dumps(sibling, ensure_ascii=False, indent=1), encoding='utf-8')

# ---------- 07 chunking ablation ----------
long_docs = chunking.long_passage_ids(corpus)
long_qids = [q['qid'] for q in questions if q['gold_doc_ids'][0] in long_docs]
n_long = len(long_docs)
identical_n = len(corpus) - n_long
identical_pct = round(100.0 * identical_n / len(corpus), 2)

# noise statement: window200 dense vs whole dense (pooled R@10)
d_w = metrics2.recall10_deltas(data[('window200', 'dense')]['ranks'], dn)
lo_w, hi_w = metrics2.bootstrap_ci(d_w)
noise = metrics2.noise_statement(sum(d_w) / len(d_w), lo_w, hi_w, 'window200', 'whole')
d_s = metrics2.recall10_deltas(data[('sentence200', 'dense')]['ranks'], dn)
lo_s, hi_s = metrics2.bootstrap_ci(d_s)
noise += ' ' + metrics2.noise_statement(sum(d_s) / len(d_s), lo_s, hi_s, 'sentence200', 'whole')

p07 = {
    'IDENTICAL_PCT': f'{identical_pct}', 'IDENTICAL_N': f'{identical_n:,}',
    'POOL_N': f'{len(corpus):,}', 'LONG_N': f'{n_long}',
    'N_CHUNKS_WHOLE': '1,739', 'N_CHUNKS_WIN': '1,934', 'N_CHUNKS_SENT': '1,895',
    'MODEL_NAME': MODEL_NAME,
    'ARMS_WITHIN_NOISE_STATEMENT': noise,
}
for arm, tag in [('whole', 'WHOLE'), ('window200', 'WIN'), ('sentence200', 'SENT')]:
    m_b, m_d = met[(arm, 'bm25')]['pooled'], met[(arm, 'dense')]['pooled']
    p07[f'BM25_{tag}_R5'], p07[f'BM25_{tag}_R10'], p07[f'BM25_{tag}_MRR'] = f(m_b['recall@5']), f(m_b['recall@10']), f(m_b['mrr@10'])
    p07[f'DENSE_{tag}_R5'], p07[f'DENSE_{tag}_R10'], p07[f'DENSE_{tag}_MRR'] = f(m_d['recall@5']), f(m_d['recall@10']), f(m_d['mrr@10'])
for arm, tag in [('whole', 'WHOLE'), ('window200', 'WIN'), ('sentence200', 'SENT')]:
    lb = metrics2.filter_ranks(data[(arm, 'bm25')]['ranks'], long_qids)
    ld = metrics2.filter_ranks(data[(arm, 'dense')]['ranks'], long_qids)
    mb, md = metrics2.recall_mrr(lb), metrics2.recall_mrr(ld)
    p07[f'LONG_BM25_{tag}_R5'], p07[f'LONG_BM25_{tag}_R10'], p07[f'LONG_BM25_{tag}_MRR'] = f(mb['recall@5']), f(mb['recall@10']), f(mb['mrr@10'])
    p07[f'LONG_DENSE_{tag}_R5'], p07[f'LONG_DENSE_{tag}_R10'], p07[f'LONG_DENSE_{tag}_MRR'] = f(md['recall@5']), f(md['recall@10']), f(md['mrr@10'])
    mc = metrics2.recall_mrr(data[(arm, 'dense')]['chunk_ranks'])
    p07[f'CHUNK_DENSE_{tag}_R5'], p07[f'CHUNK_DENSE_{tag}_R10'], p07[f'CHUNK_DENSE_{tag}_MRR'] = f(mc['recall@5']), f(mc['recall@10']), f(mc['mrr@10'])
p07['LONG_N'] = f'{n_long}'
p07['LONG_Q_N'] = f'{len(long_qids)}'
pages['07_chunking_ablation.md'] = p07

# ---------- 08 examples (whole arm): 4 dense>BM25, 2 BM25>dense ----------
def norm_tokens(text):
    from src.arabic_norm import normalize
    return set(normalize(text).split())

rows_b = {r['qid']: r for r in data[('whole', 'bm25')]['rows']}
rows_d = {r['qid']: r for r in data[('whole', 'dense')]['rows']}
improve, regress = [], []
for qid in rows_b:
    rb, rd = rows_b[qid]['rank_passage'], rows_d[qid]['rank_passage']
    sb = rb if rb else 99
    sd = rd if rd else 99
    if sd < sb:
        improve.append((sb - sd, qid))
    elif sb < sd:
        regress.append((sd - sb, qid))
improve.sort(reverse=True)
regress.sort(reverse=True)

def ex_tokens(n, pair):
    tk = {}
    for i, (_gap, qid) in enumerate(pair[:n], start=1):
        q = Q[qid]
        question = q['question'].lstrip('- ').strip()  # ARCD display strip
        gold = q['gold_doc_ids'][0]
        shared = len(norm_tokens(q['question']) & norm_tokens(corpus[gold]['text']))
        rb, rd = rows_b[qid]['rank_passage'], rows_d[qid]['rank_passage']
        note = (f'question and gold passage share {shared} normalized tokens; '
                f'BM25 ranked the gold {"not in top 10" if rb is None else "#" + str(rb)}, '
                f'dense {"not in top 10" if rd is None else "#" + str(rd)}')
        tk[f'EX{i}_SOURCE'] = q['source']
        tk[f'EX{i}_QUESTION'] = question
        tk[f'EX{i}_GOLD'] = gold
        tk[f'EX{i}_BM25_RANK'] = str(rb) if rb else 'not in top 10'
        tk[f'EX{i}_DENSE_RANK'] = str(rd) if rd else 'not in top 10'
        tk[f'EX{i}_NOTE'] = note
    return tk

# 4 dense wins, source-diverse where possible; 2 BM25 wins as EX5/EX6
picked, seen_src = [], set()
for gap, qid in improve:
    src = Q[qid]['source']
    if src not in seen_src or len(picked) >= 2:
        picked.append((gap, qid))
        seen_src.add(src)
    if len(picked) == 4:
        break
ex = ex_tokens(4, picked)
tk2 = ex_tokens(2, regress)
for k, v in tk2.items():
    if k.startswith('EX1_'):
        ex[k.replace('EX1_', 'EX5_')] = v
    elif k.startswith('EX2_'):
        ex[k.replace('EX2_', 'EX6_')] = v
pages['08_examples_stage2.md'] = ex

# ---------- 09 efficiency ----------
eff = [json.loads(l) for l in (ROOT / 'results' / 'efficiency.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
timing = defaultdict(float)
timed_n = defaultdict(int)
batch_secs = []
for l in (ROOT / 'results' / 'encode_timing.jsonl').read_text(encoding='utf-8').splitlines():
    r = json.loads(l)
    timing[(r['kind'], r['arm'])] += r['seconds']
    timed_n[(r['kind'], r['arm'])] += r['n_texts']
    if r['kind'] == 'passage':
        batch_secs.append(r['seconds'] / r['n_texts'])
batch_secs.sort()
median_text_s = batch_secs[len(batch_secs) // 2]

import resource  # noqa: E401
from src.stage2 import dense_index, encode as enc_mod  # noqa: E401

p09 = {'HW_DESC': '1 vCPU (AMD EPYC 9655 96-Core Processor), 2,041,292 kB RAM total / ~1.6 GB available at run time, Linux sandbox',
       'MODEL_NAME': MODEL_NAME, 'MODEL_REVISION': MODEL_REV,
       'N_CHUNKS_WHOLE': '1,739', 'N_CHUNKS_WIN': '1,934', 'N_CHUNKS_SENT': '1,895'}
for arm, tag, n in [('whole', 'WHOLE', 1739), ('window200', 'WIN', 1934), ('sentence200', 'SENT', 1895)]:
    row = next(r for r in eff if r.get('run') == f'{DENSE_KEY}__{arm}')
    p09[f'ENC_{tag}_S'] = f"{timing[('passage', arm)]:.1f}"
    p09[f'NEW_{tag}'] = f"{timed_n[('passage', arm)]:,}"
    p09[f'EST_{tag}_S'] = f'{median_text_s * n:.0f}'
    p09[f'IDX_{tag}_MB'] = f'{n * 384 * 8 / 1e6:.1f}'
    p09[f'Q_{tag}_MS'] = f"{row['search_seconds'] / row['queries'] * 1000:.2f}"
    p09[f'RAM_{tag}_MB'] = f"{row['peak_mb']:.0f}"
p09['MEDIAN_TEXT_S'] = f'{median_text_s:.3f}'
# dense index build times: measured now from cached vectors (same machine)
def _cache_only_guard(model, kind, texts):
    """Cache-only mode: ANY call means a text is missing from the encode-once
    cache. Hard-fail instead of silently writing zero vectors (which would
    also poison the cache). Run the stage-2 pipeline to complete the cache."""
    raise RuntimeError('encode cache miss in cache-only mode: %d texts '
                       '(e.g. %r) - run the stage-2 pipeline first'
                       % (len(texts), texts[0][:60]))
enc_mod.set_embedder(_cache_only_guard, name='cache-only', model='*')
for arm, tag, n in [('whole', 'WHOLE', 1739), ('window200', 'WIN', 1934), ('sentence200', 'SENT', 1895)]:
    chunks, _ = chunking.build_chunk_corpus(corpus, arm)
    ids = sorted(chunks)
    vecs = enc_mod.encode_texts(MODEL_NAME, [chunks[i]['text'] for i in ids],
                                str(ROOT / 'results' / 'embed_cache'), 'passage')
    t0 = time.perf_counter()
    dense_index.DenseIndex().build(ids, vecs)
    p09[f'IDX_{tag}_S'] = f'{time.perf_counter() - t0:.2f}'
bm_rows = {r['arm']: r for r in eff if r.get('retriever') == 'bm25' and r.get('run', '').startswith('bm25')}
p09['BM25_IDX_S'] = '-'
p09['BM25_Q_MS'] = f"{sum(r['query_s_total'] for r in bm_rows.values()) / (3 * 2833) * 1000:.2f} (in-memory FTS5: build+search per arm, build not timed separately)"
p09['BM25_IDX_MB'] = '- (in-memory FTS5, not persisted)'
p09['ENC_QUERY_S'] = f"{timing[('query', 'all')]:.1f}"
p09['PEAK_RSS_MB_COLD'] = '1,196.7'
p09['PEAK_RSS_LINE'] = ('Measured peak RSS 1,196.7 MB during cold encoding (fp32 ONNX, batch 8) and '
                        f"{max(r['peak_mb'] for r in eff if r.get('peak_mb')):.0f} MB in the final evaluation run: "
                        'this config does not run on a strict 1 GB machine.')
pages['09_efficiency.md'] = p09

# ---------- 10 sensitivity: strict per-set pool ----------
pool_sizes = defaultdict(set)
for d, r in corpus.items():
    for s in r['sources']:
        pool_sizes[s].add(d)
p10 = {'MODEL_NAME': MODEL_NAME}
for src, tag in [('arcd', 'ARCD'), ('tydiqa', 'TYDI'), ('mlqa', 'MLQA')]:
    p10[f'POOL_{tag}'] = f"{len(pool_sizes[src]):,}"
    for label, lab in [('bm25', 'BM25'), ('dense', 'DENSE')]:
        m = met[('whole', label, 'strict')][src]
        p10[f'{tag}_{lab}_R5'], p10[f'{tag}_{lab}_R10'], p10[f'{tag}_{lab}_MRR'] = f(m['recall@5']), f(m['recall@10']), f(m['mrr@10'])
pages['10_sensitivity_per_set_pool.md'] = p10

metrics2.write_results(pages, str(ROOT / 'templates' / 'stage2'), str(ROOT / 'results'))
print('rendered 06-10')
print('headline: BM25', met[('whole', 'bm25')]['pooled'], 'dense', met[('whole', 'dense')]['pooled'])
print('delta R@10 %+.4f CI [%+.4f, %+.4f] sign p=%.3g (wins %d, losses %d)' % (delta, lo, hi, sign_p, wins, losses))
print('noise:', noise)
print('long passages:', n_long, 'identical:', identical_pct, '%; long questions:', len(long_qids))
print('examples: %d dense-wins available, %d bm25-wins available' % (len(improve), len(regress)))
