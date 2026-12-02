# Failure taxonomy guide

Population: questions where e5-small (whole) and the best arm both miss the top 10. Sample: 100, stratified by source,
seed 20261202 (`src/stage3/sampling.py`). Labels are assigned by the team, not by an independent panel. With n=100 (and 20 for
the second-rater check) every count carries wide uncertainty; report counts, not percentages as findings.

Decision order (take the first category that applies; this makes ties reproducible):
1. **(a) Gold too narrow**: another passage in the pool also answers the question correctly but is not in gold_doc_ids.
2. **(d) Near-duplicate passages**: a retrieved passage near-identical to gold (same text modulo small edits) outranks gold, or duplicates fill the top 10.
3. **(b) Underspecified**: the question alone (without its source article) fits several passages; e.g. "when was he born" with no entity.
4. **(e) Entity/number confusion**: the retrieved top passage is about a similar entity, date or number (wrong person, year, place) than the question asks.
5. **(c) Lexical/morphological**: question and gold share meaning but not surface form (Arabic clitics, prefixes, root variants, spelling or hamza variants, transliteration) and the top passages match lexically instead.
6. **(f) Other**: none of the above; the one-line reason must say what was seen.

CSV columns: qid, source, gold_rank_<arm> per arm (blank = not retrieved), category, reason (one line). Do not edit categories after seeing
the agreement result. Moustafa's 20 questions come from a blinded sheet without categories or ranks.
