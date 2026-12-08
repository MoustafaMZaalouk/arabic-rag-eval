"""Stage-3 metrics (owner: Mona). Conformed to docs/STAGE3_INTERFACE.md (2026-12-02).

Contract implemented here:
- Rank files results/ranks3/<arm>__N<N>.jsonl: header row + one row per question
  with rank_first_stage, rank_final and ranked_passages (top-10). Miss = rank None
  (metrics2 convention; a 0/None mix-up once caused a real ZeroDivisionError).
  Stage-2 rank files (results/ranks/) are read for the first-stage rows and the
  e5-small baseline; both schemas are accepted.
- Metric/stat definitions come from src.stage2.metrics2 unchanged (ranks as
  {qid: rank|None}, paired bootstrap 10,000 resamples seed 20261202, exact
  sign test) so stage-2 and stage-3 numbers stay comparable.
- Significance: every stage-3 arm (RRF control included) vs the e5-small
  whole-passage first stage; CI on pooled Recall@10 delta. "No 'better'
  without a CI"; negative results are reported as-is.
- Rerank ceiling / truncation: ceiling = first-stage recall@N (gold among the
  N candidates the reranker saw); truncation rate = 1 - ceiling.
- Failure taxonomy: population = questions where BOTH e5-small (whole arm)
  AND the best stage-3 arm miss the top 10; best arm picked by the PRE-STATED
  rule (highest pooled MRR@10), recorded before any labeling. Frozen sample
  and Moustafa subset come from src.stage3.sampling (seed 20261202, n=100 /
  n=20). Category names are sampling.CATEGORIES exactly. This module never
  assigns labels: it consumes label files (results/15, results/16) and
  computes counts / agreement only.
- CSVs: results/15_failure_taxonomy.csv and results/16_taxonomy_annotator_a_raw.csv
  share the schema qid,source,gold_rank_bm25,gold_rank_e5,gold_rank_best_arm,
  category,reason.
- Templates templates/stage3/{12,13,14}.md are filled by the mapping builders
  below; metrics2.render_template raises on any unfilled token, so a rendered
  table can never silently ship a placeholder.

Pure stdlib. Timings are never measured here (Dr. Hesham): efficiency numbers
are rendered from results/efficiency3.jsonl recorded by the pipeline.
"""

import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))
from src.stage2.metrics2 import (recall_mrr, recall_mrr_by_source, bootstrap_ci,
                                 sign_test_p, recall10_deltas, wins_losses,
                                 render_template,
                                 BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED)
from src.stage3.sampling import (CATEGORIES, stratified_sample, moustafa_subset,
                                 agreement)

MISS_TOKEN = "miss"


def fmt_p(p):
    return '<0.000001' if p < 1e-6 else '%g' % p


# ---------------------------------------------------------------- rank files

def load_rank_file(path):
    """Read a stage-2 or stage-3 rank file. Returns (header, {qid: row}).
    Header = first line without a qid (carries arm/N/seed/revision facts)."""
    header, rows = None, {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "qid" not in obj:
                if header is None:
                    header = obj
                continue
            rows[obj["qid"]] = obj
    return header, rows


def _rank_from_passages(row):
    """Collapsed passage-level rank of the gold in ranked_passages
    (None = not present, the metrics2 convention). Accepts [[pid, score], ...]
    and plain [pid, ...] top-10 lists."""
    ids = [(e[0] if isinstance(e, (list, tuple)) else e)
           for e in (row.get("ranked_passages") or [])]
    gold = row.get("gold_pid")
    return ids.index(gold) + 1 if gold in ids else None


def final_rank(row):
    """Rank used for all stage-3 metrics. None = miss."""
    if "rank_final" in row:
        return row["rank_final"]
    return _rank_from_passages(row)


def first_stage_rank(row):
    if "rank_first_stage" in row:
        return row["rank_first_stage"]
    return _rank_from_passages(row)


def final_ranks(rows):
    """{qid: row} -> {qid: rank|None}, ready for metrics2 functions."""
    return {qid: final_rank(r) for qid, r in rows.items()}


def first_stage_ranks(rows):
    return {qid: first_stage_rank(r) for qid, r in rows.items()}


def load_ranks3(results_dir, arm, n):
    return load_rank_file(os.path.join(results_dir, "ranks3",
                                       "%s__N%d.jsonl" % (arm, n)))


def source_of(rows):
    return {qid: r.get("source", "?") for qid, r in rows.items()}


def per_source_metrics(rows):
    """{source: recall_mrr(...)} + 'pooled', from rows carrying 'source'."""
    by = {}
    for qid, r in rows.items():
        by.setdefault(r.get("source", "?"), {})[qid] = final_rank(r)
    out = {s: recall_mrr(v) for s, v in sorted(by.items())}
    out["pooled"] = recall_mrr(final_ranks(rows))
    return out


# ------------------------------------------------------------- core tables

def comparison_row(name_a, rows_a, name_b, rows_b):
    """One comparison row: pooled metrics for both arms on shared questions,
    delta in Recall@10 (a - b) with a paired bootstrap 95% CI and an exact
    sign test."""
    ranks_a, ranks_b = final_ranks(rows_a), final_ranks(rows_b)
    common = set(ranks_a) & set(ranks_b)
    ranks_a = {q: ranks_a[q] for q in common}
    ranks_b = {q: ranks_b[q] for q in common}
    if not common:
        raise SystemExit("no shared qids between %s and %s" % (name_a, name_b))
    ma, mb = recall_mrr(ranks_a), recall_mrr(ranks_b)
    deltas = recall10_deltas(ranks_a, ranks_b)
    w, l = wins_losses(ranks_a, ranks_b)
    lo, hi = bootstrap_ci(deltas)
    return {"arm": name_a, "n": len(common),
            "recall@5": ma["recall@5"], "recall@10": ma["recall@10"],
            "mrr@10": ma["mrr@10"],
            "baseline": name_b,
            "baseline_recall@10": mb["recall@10"],
            "delta_recall@10": round(ma["recall@10"] - mb["recall@10"], 4),
            "ci95": [round(lo, 4), round(hi, 4)], "wins": w, "losses": l,
            "sign_p": sign_test_p(w, l)}


def comparison_rows(arms, baseline_key):
    """arms: {name: {qid: row}}; every arm vs the named baseline (per Dr.
    Hesham: the e5-small whole-arm first stage)."""
    return [comparison_row(name, rows, baseline_key, arms[baseline_key])
            for name, rows in sorted(arms.items())]


def comparison_markdown(rows):
    lines = ["| Arm | n | Recall@5 | Recall@10 | MRR@10 | baseline | base R@10 | "
             "delta R@10 | 95% CI | wins/losses | sign p |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        lines.append("| %s | %d | %.4f | %.4f | %.4f | %s | %.4f | %+.4f | "
                     "[%+.4f, %+.4f] | %d/%d | %s |" % (
                         r["arm"], r["n"], r["recall@5"], r["recall@10"],
                         r["mrr@10"], r["baseline"], r["baseline_recall@10"],
                         r["delta_recall@10"], r["ci95"][0], r["ci95"][1],
                         r["wins"], r["losses"], fmt_p(r["sign_p"])))
    return "\n".join(lines)


def recall_at(ranks, k):
    """ranks: {qid: rank|None}."""
    n = len(ranks)
    return round(sum(1 for r in ranks.values() if r is not None and r <= k) / n, 4) \
        if n else 0.0


def recall_at_by_source(rows, k):
    """rows: {qid: row} (final ranks); per-source recall@k plus pooled."""
    by = {}
    for qid, r in rows.items():
        by.setdefault(r.get("source", "?"), {})[qid] = final_rank(r)
    out = {s: recall_at(v, k) for s, v in sorted(by.items())}
    out["pooled"] = recall_at(final_ranks(rows), k)
    return out


def supported_depth(rows, header=None):
    """Deepest rank a file can speak for: the header's k (stored depth), else
    the longest stored list. Rows with shorter lists are genuine short
    candidate sets (a miss there is a true miss), not truncation."""
    if header and header.get("k"):
        return header["k"]
    return max((len(r.get("ranked_passages") or []) for r in rows.values()),
               default=0)


def ceiling_truncation(first_stage_rows, ns=(20, 50), headers=None,
                       path_hint="rank file"):
    """first_stage_rows: {arm_name: {qid: row}} of FIRST-STAGE lists;
    headers: optional {arm_name: header} from load_rank_file. Returns
    {arm: {N: {'ceiling': recall@N, 'truncation': 1 - recall@N}}}. Ceiling =
    the best a reranker at depth N can reach; truncation rate = the share of
    questions whose gold never entered the candidate set. Refuses to compute
    a ceiling deeper than a file can support: a stage-2 top-10 file cannot
    say whether a miss was rank 11 or 110, so N beyond its stored depth needs
    rank_first_stage (from the re-derived k>=50 lists: the pre-run gate
    output or ranks3 rows)."""
    out = {}
    for arm, rows in first_stage_rows.items():
        depth = supported_depth(rows, (headers or {}).get(arm))
        out[arm] = {}
        for n in ns:
            ranks = {}
            for qid, r in rows.items():
                if "rank_first_stage" in r:
                    ranks[qid] = r["rank_first_stage"]
                elif n <= depth:
                    ranks[qid] = _rank_from_passages(r)
                else:
                    raise SystemExit(
                        "ceiling@%d on arm %s needs re-derived first-stage "
                        "lists (rank_first_stage or a top-%d list); this file "
                        "supports depth %d (%s). Use the pre-run gate output "
                        "/ ranks3 first-stage rows, not stage-2 top-10 "
                        "files." % (n, arm, n, depth, path_hint))
            c = recall_at(ranks, n)
            out[arm][n] = {"ceiling": c, "truncation": round(1.0 - c, 4)}
    return out


def recall_deep_report(rows_by_arm, questions, ks=(5, 10, 20, 50)):
    """Independent recompute of first-stage Recall@k per arm/source (Dr.
    Hesham's call 1: report Recall@20/@50 per source). rows_by_arm:
    {arm: {qid: row}} of first-stage lists; questions: the questions.jsonl
    list (used by metrics2.recall_mrr_by_source conventions)."""
    report = {}
    for arm, rows in sorted(rows_by_arm.items()):
        ranks = first_stage_ranks(rows)
        entry = {}
        for k in ks:
            by = {}
            for qid, r in rows.items():
                by.setdefault(r.get("source", "?"), {})[qid] = \
                    first_stage_rank(r)
            entry["recall@%d" % k] = {s: recall_at(v, k) for s, v in sorted(by.items())}
            entry["recall@%d" % k]["pooled"] = recall_at(ranks, k)
        report[arm] = entry
    return report


# --------------------------------------------------------------- best arm

def pick_best_arm(arm_final_rows, exclude=()):
    """PRE-STATED RULE (recorded before any taxonomy labeling): the best
    stage-3 arm is the one with the highest pooled MRR@10. Ties break by
    arm name for determinism. Returns (arm_name, mrr10)."""
    scored = []
    for name, rows in arm_final_rows.items():
        if name in exclude:
            continue
        m = recall_mrr(final_ranks(rows))
        scored.append((m["mrr@10"], name))
    if not scored:
        raise SystemExit("no stage-3 arms to choose from")
    scored.sort(key=lambda t: (-t[0], t[1]))
    return scored[0][1], scored[0][0]


# ------------------------------------------------------- failure taxonomy

def taxonomy_population(e5_first_rows, best_arm_rows):
    """Questions where BOTH e5-small (whole arm, first stage) AND the best
    stage-3 arm miss the top 10. Returns sorted [(qid, source)]."""
    pop = []
    for qid, row in e5_first_rows.items():
        r_e5 = first_stage_rank(row)
        best = best_arm_rows.get(qid)
        r_best = final_rank(best) if best else None
        miss_e5 = r_e5 is None or r_e5 > 10
        miss_best = r_best is None or r_best > 10
        if miss_e5 and miss_best:
            pop.append((qid, row.get("source", "?")))
    return sorted(pop)


def frozen_sample(population, total=100):
    """The frozen labeling sample: Rana's deterministic stratified sampler,
    seed 20261202. Same input -> same output, verifiable by anyone."""
    return stratified_sample(population, total=total)


def frozen_moustafa_subset(sample, total=20):
    return moustafa_subset(sample, total=total)


def _gold_rank(rows, qid, which):
    row = rows.get(qid)
    if row is None:
        return None
    return first_stage_rank(row) if which == "first" else final_rank(row)


def _rank_cell(r):
    return str(r) if r is not None else MISS_TOKEN


def write_taxonomy_csv(path, labeled, bm25_first, e5_first, best_final):
    """results/15_failure_taxonomy.csv (and results/16_taxonomy_annotator_a_raw.csv
    for annotator A's 20-question subset). labeled: [(qid, source, category,
    reason)]; the labels are two AI annotators', not the repository owner's.
    with category in sampling.CATEGORIES. Exact schema per the interface
    contract. Never invent labels: this only writes labels given to it."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["qid", "source", "gold_rank_bm25", "gold_rank_e5",
                    "gold_rank_best_arm", "category", "reason"])
        for qid, source, category, reason in labeled:
            if category not in CATEGORIES:
                raise SystemExit("unknown category %r for %s" % (category, qid))
            w.writerow([qid, source,
                        _rank_cell(_gold_rank(bm25_first, qid, "first")),
                        _rank_cell(_gold_rank(e5_first, qid, "first")),
                        _rank_cell(_gold_rank(best_final, qid, "final")),
                        category, reason])
    return path


def read_labels_csv(path):
    """Inverse of write_taxonomy_csv: {qid: (category, reason)}."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["qid"]] = (row["category"], row.get("reason", ""))
    return out


def taxonomy_stats(labels):
    """labels: {qid: category} or {qid: (category, reason)}. Counts over the
    frozen CATEGORIES, with the mandated small-sample caveat. Labels outside
    the frozen set are a hard error."""
    cats = {qid: (v[0] if isinstance(v, tuple) else v) for qid, v in labels.items()}
    unknown = sorted(set(cats.values()) - set(CATEGORIES))
    if unknown:
        raise SystemExit("labels outside frozen taxonomy: %s" % unknown)
    n = len(cats)
    counts = {c: sum(1 for v in cats.values() if v == c) for c in CATEGORIES}
    return {"n": n, "counts": counts,
            "shares": {c: (counts[c] / n if n else 0.0) for c in CATEGORIES},
            "caveat": ("Counts describe the labeled sample of %d, not the full "
                       "population; sampling was deterministic (seed 20261202), "
                       "stratified by source." % n)}


def label_agreement(team_labels, moustafa_labels):
    """Raw agreement + Cohen's kappa via sampling.agreement (its small-n
    caveat is carried in the result and must stay in the rendered page)."""
    team = {q: (v[0] if isinstance(v, tuple) else v) for q, v in team_labels.items()}
    mo = {q: (v[0] if isinstance(v, tuple) else v) for q, v in moustafa_labels.items()}
    return agreement(team, mo)


# ------------------------------------------------------- template mappings

_ARM_TOKENS = {"bm25": "BM25", "e5": "E5", "rrf": "RRF",
               "bm25_rr": "BM25RR", "e5_rr": "E5RR", "rrf_rr": "RRFRR"}


def _arm_tokens(prefix, rows):
    m = recall_mrr(final_ranks(rows))
    return {"%s_R5" % prefix: "%.4f" % m["recall@5"],
            "%s_R10" % prefix: "%.4f" % m["recall@10"],
            "%s_MRR" % prefix: "%.4f" % m["mrr@10"]}


def _sig_tokens(prefix, rows, baseline_rows):
    ranks = {q: final_rank(r) for q, r in rows.items()}
    base = {q: final_rank(baseline_rows[q]) for q in ranks}
    deltas = recall10_deltas(ranks, base)
    lo, hi = bootstrap_ci(deltas)
    w, l = wins_losses(ranks, base)
    ma, mb = recall_mrr(ranks), recall_mrr(base)
    return {"%s_DELTA" % prefix: "%+.4f" % (ma["recall@10"] - mb["recall@10"]),
            "%s_CI_LO" % prefix: "%+.4f" % lo,
            "%s_CI_HI" % prefix: "%+.4f" % hi,
            "%s_SIGN_P" % prefix: fmt_p(sign_test_p(w, l))}


def build_headline_mapping(first_stage, stage3, e5_baseline_rows, ns, card,
                           extra_note="not run (extra)"):
    """Tokens for templates/stage3/12_stage3_headline.md.
    first_stage: {'bm25': rows, 'e5': rows, 'rrf': rows} (RRF = the mandatory
    no-rerank control). stage3: {('bm25_rr', 20): rows, ...} for the arms
    actually run. e5_baseline_rows: the e5-small whole-arm FIRST-STAGE rows
    (the significance baseline per Dr. Hesham). ns: depths per first stage
    for the ceiling table, e.g. {'bm25': (20, 50), 'e5': (20, 50), 'rrf':
    (20, 50)}. Arms planned EXTRA but not run render as 'not run (extra)'."""
    m = {"RERANKER_NAME": card["hf_id"].split("/")[-1],
         "RERANKER_REVISION": card["revision"],
         "RERANKER_LICENSE": card["license"]}
    for arm in ("bm25", "e5"):
        m.update(_arm_tokens(_ARM_TOKENS[arm], first_stage[arm]))
    m.update(_arm_tokens("RRF", first_stage["rrf"]))
    m.update(_sig_tokens("RRF", first_stage["rrf"], e5_baseline_rows))
    for (arm, n), rows in sorted(stage3.items()):
        prefix = "%s%d" % (_ARM_TOKENS[arm], n)
        m.update(_arm_tokens(prefix, rows))
        m.update(_sig_tokens(prefix, rows, e5_baseline_rows))
    for arm in ("bm25_rr", "e5_rr", "rrf_rr"):
        for n in (20, 50):
            prefix = "%s%d" % (_ARM_TOKENS[arm], n)
            if (arm, n) not in stage3:
                for suf in ("R5", "R10", "MRR", "DELTA", "CI_LO", "CI_HI",
                            "SIGN_P"):
                    m.setdefault("%s_%s" % (prefix, suf), extra_note)
    ceil = ceiling_truncation({a: first_stage[a] for a in ("bm25", "e5", "rrf")},
                              ns=(20, 50))
    for arm in ("bm25", "e5", "rrf"):
        for n in ns.get(arm, (20, 50)):
            c = ceil[arm][n]
            m["%s_CEIL%d" % (_ARM_TOKENS[arm], n)] = "%.4f" % c["ceiling"]
            m["%s_TRUNC%d" % (_ARM_TOKENS[arm], n)] = "%.4f" % c["truncation"]
    return m


def build_efficiency_mapping(hw_desc, card, efficiency3_records, dropped):
    """Tokens for templates/stage3/13_stage3_efficiency.md.
    efficiency3_records: rows from results/efficiency3.jsonl (recorded by the
    pipeline; never measured here). dropped: rerankers.DROPPED_RERANKERS."""
    lat = {}
    peak = None
    for rec in efficiency3_records:
        if rec.get("measure") == "rerank_latency_ms_mean":
            lat[rec["n"]] = rec["value"]
        if rec.get("measure") == "peak_rss_mb":
            peak = rec["value"] if peak is None else max(peak, rec["value"])
    lines = ["- %s (%s): %s" % (name, info["license"], info["reason"])
             for name, info in dropped.items()]
    return {"HW_DESC": hw_desc,
            "RERANKER_NAME": card["hf_id"].split("/")[-1],
            "RERANKER_REVISION": card["revision"],
            "WEIGHTS_MB": "%.0f" % (card["weights_bytes_fp32"] / 1e6),
            "LAT20_MS": "%.1f" % lat[20],
            "LAT50_MS": ("%.1f" % lat[50]) if 50 in lat else "not run",
            "PEAK_RSS_MB": "%.0f" % peak,
            "DROPPED_LIST": "\n".join(lines)}


_CAT_TOKEN = {"a_gold_too_narrow": "A", "b_underspecified": "B",
              "c_lexical_morphological": "C", "d_near_duplicate": "D",
              "e_entity_number": "E", "f_other": "F"}


def build_taxonomy_mapping(pop_n, sample_labels, moustafa_labels=None):
    """Tokens for templates/stage3/14_failure_taxonomy.md. sample_labels:
    {qid: category} for the frozen sample; moustafa_labels: {qid: category}
    for annotator A's subset. The labels are two AI annotators', not the
    repository owner's."""
    stats = taxonomy_stats(sample_labels)
    m = {"POP_N": str(pop_n), "SAMPLE_N": str(stats["n"])}
    for cat in CATEGORIES:
        t = _CAT_TOKEN[cat]
        m["CAT_%s_N" % t] = str(stats["counts"][cat])
        m["CAT_%s_PCT" % t] = "%.0f%%" % (100.0 * stats["shares"][cat])
    if moustafa_labels:
        ag = label_agreement(sample_labels, moustafa_labels)
        n_agree = int(round(ag["raw"] * ag["n"])) if ag["raw"] is not None else 0
        m.update({"MO_N": str(ag["n"]),
                  "AGREE_PCT": ("%.0f%%" % (100.0 * ag["raw"]))
                  if ag["raw"] is not None else "n/a",
                  "AGREE_N": str(n_agree)})
    else:
        m.update({"MO_N": "pending", "AGREE_PCT": "pending",
                  "AGREE_N": "pending"})
    return m


def render(results_dir, template_name, mapping):
    """Render templates/stage3/<template_name> into results/<template_name>.
    metrics2.render_template raises on any unfilled token."""
    repo = os.path.join(os.path.dirname(__file__), '..', '..')
    with open(os.path.join(repo, "templates", "stage3", template_name),
              encoding="utf-8") as f:
        text = f.read()
    out = render_template(text, mapping)
    path = os.path.join(results_dir, template_name)
    with open(path, "w", encoding="utf-8") as f:
        f.write(out)
    return path


if __name__ == "__main__":
    # Contract self-check on a tiny synthetic run (no network, no data needed).
    bm25 = {"q1": {"qid": "q1", "source": "arcd", "gold_pid": "p1",
                   "rank_first_stage": 1, "rank_final": 1,
                   "ranked_passages": [["p1", 9.0], ["p2", 1.0]]},
            "q2": {"qid": "q2", "source": "tydiqa", "gold_pid": "p3",
                   "rank_first_stage": 30, "rank_final": None,
                   "ranked_passages": [["p4", 5.0]]},
            "q3": {"qid": "q3", "source": "mlqa", "gold_pid": "p9",
                   "rank_first_stage": None, "rank_final": None,
                   "ranked_passages": []}}
    e5 = {"q1": {"qid": "q1", "source": "arcd", "gold_pid": "p1",
                 "rank_first_stage": 2, "rank_final": 2,
                 "ranked_passages": [["p5", 0.9], ["p1", 0.8]]},
          "q2": {"qid": "q2", "source": "tydiqa", "gold_pid": "p3",
                 "rank_first_stage": 15, "rank_final": 3,
                 "ranked_passages": [["p6", 0.9], ["p7", 0.8], ["p3", 0.7]]},
          "q3": {"qid": "q3", "source": "mlqa", "gold_pid": "p9",
                 "rank_first_stage": None, "rank_final": None,
                 "ranked_passages": []}}
    row = comparison_row("e5_rr N=20", e5, "bm25 first stage", bm25)
    assert row["n"] == 3 and row["wins"] == 1 and row["losses"] == 0
    assert abs(row["delta_recall@10"] - 1 / 3) < 1e-4
    ct = ceiling_truncation({"bm25": bm25, "e5": e5}, ns=(20, 50))
    assert abs(ct["bm25"][20]["ceiling"] - 1 / 3) < 1e-3
    assert abs(ct["e5"][20]["truncation"] - 1 / 3) < 1e-3
    pop = taxonomy_population(e5, bm25)
    # q2: e5 first-stage rank 15 (miss top-10) AND best arm misses -> in.
    # q3: both miss entirely -> in. q1: both hit -> out.
    assert pop == [("q2", "tydiqa"), ("q3", "mlqa")]
    stats = taxonomy_stats({"q3": "f_other"})
    assert stats["counts"]["f_other"] == 1 and stats["n"] == 1
    ag = label_agreement({"q3": "f_other", "q1": "e_entity_number"},
                         {"q3": "f_other", "q1": "f_other"})
    assert ag["n"] == 2 and ag["raw"] == 0.5
    best, mrr = pick_best_arm({"rrf_rr": e5, "bm25_rr": bm25})
    # bm25: MRR (1 + 0 + 0)/3 = 0.333; e5: (1/2 + 1/3 + 0)/3 = 0.278
    assert best == "bm25_rr"
    mp = build_headline_mapping(
        {"bm25": bm25, "e5": e5, "rrf": e5},
        {("e5_rr", 20): e5, ("bm25_rr", 20): bm25},
        e5, {"bm25": (20, 50), "e5": (20, 50), "rrf": (20, 50)},
        {"hf_id": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
         "revision": "1427fd652930e4ba29e8149678df786c240d8825",
         "license": "Apache-2.0"})
    assert mp["RERANKER_NAME"] == "mmarco-mMiniLMv2-L12-H384-v1"
    assert mp["BM25RR50_R10"] == "not run (extra)"
    assert mp["E5_R10"] == "0.6667"
    tm = build_taxonomy_mapping(2, {"q2": "c_lexical_morphological",
                                    "q3": "f_other"})
    assert tm["POP_N"] == "2" and tm["CAT_F_N"] == "1"
    print("metrics3 v4 contract self-check OK")
