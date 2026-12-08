# Stage 3 failure taxonomy

Population: {{POP_N}} questions where BOTH e5-small (whole arm, first stage) and
the best stage-3 arm miss the gold passage in the top 10. The best arm is chosen
by the rule fixed before any labelling: highest pooled MRR@10, which is
{{BEST_ARM}}.

Sample: 100 questions, drawn deterministically (seed 20261202, stratified by
source): {{SAMPLE100}}. Labelled: {{LABELLED_N}} of those 100, the deterministic
subset drawn with the moustafa20 salt: {{LABELLED_BREAKDOWN}}.

The counts below describe the {{LABELLED_N}} labelled questions, not the
population and not the 100. Every count carries an n={{LABELLED_N}} sample-size
caveat: the draw was deterministic and source-stratified, so these counts are a
read on this sample, not an estimate with a confidence interval.

| Category | Count | Share of sample |
| --- | --- | --- |
| (a) gold too narrow, or another pool passage also answers | {{CAT_A_N}} | {{CAT_A_PCT}} |
| (b) underspecified question | {{CAT_B_N}} | {{CAT_B_PCT}} |
| (c) lexical/morphological mismatch | {{CAT_C_N}} | {{CAT_C_PCT}} |
| (d) near-duplicate passages | {{CAT_D_N}} | {{CAT_D_PCT}} |
| (e) entity/number confusion | {{CAT_E_N}} | {{CAT_E_PCT}} |
| (f) other | {{CAT_F_N}} | {{CAT_F_PCT}} |

## Referent coding

Each of the {{LABELLED_N}} questions was coded once for whether it can be
resolved without its source context, independently of its failure category. The
counts are read off the table below, which is committed at
results/labels/referent_coding.csv, so they can be checked row by row rather than
taken on trust.

| Code | What it means | Questions |
| --- | --- | --- |
| (i) | pronoun or missing subject with no antecedent | {{REF_I}} |
| (ii) | unbound definite noun as the only anchor | {{REF_II}} |
| (iii) | self-contained | {{REF_III}} |

| Question | Code | Anchor that is missing, or that holds |
| --- | --- | --- |
{{REF_TABLE}}

## Annotators and agreement

{{ANNOTATORS}}

Pre-rule reliability: raw agreement {{AGREE_PCT}} ({{AGREE_N}} of {{MO_N}}),
Cohen's kappa {{KAPPA}}. At n={{MO_N}} that is a rough check, not a validation:
the interval is wide, and a handful of rows move kappa by roughly 0.1 in either
direction. The counts above are the reconciled set, which is a consensus, not an
agreement measure; the two figures in this paragraph were computed before the
boundary rules were fixed.

## Disagreements, verbatim

{{DISAGREEMENTS}}

## Retrieval note

{{RETRIEVAL_NOTE}}

| Arm | Recall@10, exact-gold | Recall@10, crediting duplicates | Shift | delta R@10 vs e5 first stage (exact -> credited) |
| --- | --- | --- | --- | --- |
{{CREDIT_TABLE}}

Labels: results/15_failure_taxonomy.csv (reconciled set), results/16_taxonomy_annotator_a_raw.csv
(annotator A as submitted) and results/17_taxonomy_annotator_b_raw.csv (annotator B's
independent set). All three share the schema qid, source, gold_rank_bm25,
gold_rank_e5, gold_rank_best_arm, category, reason. The instrument both annotators
worked from, with the retrieved top-10 per arm, is results/labels/.
