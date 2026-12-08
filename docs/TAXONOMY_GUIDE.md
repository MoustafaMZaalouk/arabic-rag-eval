# Failure taxonomy guide

Population: questions where e5-small (whole arm, first stage) and the best stage-3 arm both miss
the gold passage in the top 10. Sample: 100 questions, drawn deterministically (seed 20261202,
stratified by source, `src/stage3/sampling.py`); 20 of those 100 were labelled, and every count in
the report refers to those 20, not to the 100. Labels are by two AI annotators working with the
author (annotator A and annotator B), not by an independent human panel; the report states this and
reports the counts with the n=20 caveat. The rendered report is
`results/14_failure_taxonomy.md`.

Decision order (take the first category that applies; this makes ties reproducible):
1. **(a) Gold too narrow**: another passage in the pool actually answers the question correctly - the answer is present in its text - but is not in `gold_doc_ids`.
2. **(d) Near-duplicate or same-article passages competing**: a near-identical passage, or the lead chunk of the same article, outranks gold, and two distinct passages genuinely compete as answers. Applies only when no other passage actually answers; if one does, (a) applies.
3. **(b) Underspecified**: the question alone (without its source article) fits several passages; e.g. "when was he born" with no entity.
4. **(e) Entity/number confusion**: the retrieved top passage is about a similar entity, date or number (wrong person, year, place) than the question asks.
5. **(c) Lexical/morphological**: question and gold share meaning but not surface form (Arabic clitics, prefixes, root variants, spelling or hamza variants, transliteration, typos in the question) and the top passages match lexically instead.
6. **(f) Other**: none of the above; the one-line reason must say what was seen.

CSV columns: qid, source, gold_rank_<arm> per arm (blank = not retrieved), category, reason (one
line). Raw labels are recorded before any agreement figure is computed. Later adjudication is
documented separately - the reconciled set in `results/labels/consensus.csv` and the disagreement
record in `results/14_failure_taxonomy.md` - and the pre-rule agreement figure is reported beside
the reconciled counts, not instead of them. Claims in a reason that a passage duplicates the gold
are corrected in `results/labels/annotator_a_erratum.md`.
