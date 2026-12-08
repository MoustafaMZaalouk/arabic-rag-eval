# Annotator A erratum: "duplicate of the gold" claims

Annotator A's raw reasons on four of the twenty questions describe a retrieved passage as a
duplicate of the gold passage. No two passages in the pool share an identical text: hashing the
whitespace-normalised text of all 1,739 passages gives zero groups. In each of these rows the
passage the reason calls a duplicate is the gold passage itself.

`results/16_taxonomy_annotator_a_raw.csv` is kept byte-identical, as submitted. This file is the
correction of record; results/14_failure_taxonomy.md carries the same statement in one sentence.

- Row 3, `16f91d383d1176bc30b065410c5e2f9147fbe099`: the passage called "a duplicate of the gold at
  rank 1" on bm25_rr is the gold passage itself (`p_7bca44480a10`). On rrf the rank-1 passage is a
  different passage (`p_92bd53ae08c6`), which shares no identical text with the gold.
- Row 6, `a179503969683977e4f88880fb5c79daf279587c`: `p_1a7e563712d3` is the gold passage itself,
  ranked first by e5_rr.
- Row 16, `validation:243469500443`: `p_78b98cd6f6f7` is the gold passage itself, ranked sixth by
  e5_rr.
- Row 17, `validation:335623422839`: `p_c587965ab333` is the gold passage itself, ranked eighth by
  e5_rr.

In every row the pool holds no exact-duplicate texts, so no duplicate could have been credited or
missed by the exact-gold metric.
