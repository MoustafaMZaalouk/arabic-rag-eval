# Stage 3 failure taxonomy

Population: 159 questions where BOTH e5-small (whole arm, first stage) and
the best stage-3 arm miss the gold passage in the top 10. The best arm is chosen
by the rule fixed before any labelling: highest pooled MRR@10, which is
rrf_rr (pooled MRR@10 0.8255).

Sample: 100 questions, drawn deterministically (seed 20261202, stratified by
source): arcd 44, mlqa 49, tydiqa 7. Labelled: 20 of those 100, the deterministic
subset drawn with the moustafa20 salt: arcd 9, mlqa 10, tydiqa 1.

The counts below describe the 20 labelled questions, not the
population and not the 100. Every count carries an n=20 sample-size
caveat: the draw was deterministic and source-stratified, so these counts are a
read on this sample, not an estimate with a confidence interval.

| Category | Count | Share of sample |
| --- | --- | --- |
| (a) gold too narrow, or another pool passage also answers | 1 | 5% |
| (b) underspecified question | 12 | 60% |
| (c) lexical/morphological mismatch | 5 | 25% |
| (d) near-duplicate passages | 2 | 10% |
| (e) entity/number confusion | 0 | 0% |
| (f) other | 0 | 0% |

## Referent coding

Each of the 20 questions was coded once for whether it can be
resolved without its source context, independently of its failure category. The
counts are read off the table below, which is committed at
results/labels/referent_coding.csv, so they can be checked row by row rather than
taken on trust.

| Code | What it means | Questions |
| --- | --- | --- |
| (i) | pronoun or missing subject with no antecedent | 13 |
| (ii) | unbound definite noun as the only anchor | 4 |
| (iii) | self-contained | 3 |

| Question | Code | Anchor that is missing, or that holds |
| --- | --- | --- |
| 0cea2073f20ccdd1c49b4b53d9e6e488a3fa3bd5 | (i) | possessive suffix on 'mission'; nothing names the subject |
| 137b300e0a41caefa7c1f31eb35fbf6cc79997cf | (ii) | 'the couples' is the only anchor: no couple, culture or occasion is named |
| 16f91d383d1176bc30b065410c5e2f9147fbe099 | (ii) | 'the land' is the only anchor: no war, army or territory is named |
| 1ccf7e8dbf2086ebe3c796852a344176ac58b542 | (i) | possessive on 'his age' and 'his grandson'; the person is never named |
| 97e433b313f175428bc64345552321a1d2b63300 | (i) | 'being him' and 'with it'; the person is never named |
| a179503969683977e4f88880fb5c79daf279587c | (ii) | the only anchor is the token 'yadila', which does not occur in the corpus; the question holds no pronoun |
| arabic--6656750768356246625-13 | (iii) | capital of Georgia: the entity is named |
| b8682fcc474fd55c0af13f47a0a8426bd8f2a1e8 | (i) | plural subject 'they were living'; no antecedent |
| ce775ccadc5214d8ed1e3297d7831105dc16eed7 | (i) | subject 'they try'; no antecedent |
| e610711e1e4ab8921da602f460bd3762d3bf7fde | (ii) | 'the symbol' is the only anchor, definite and unbound |
| ed926cadfd14f72e7268ee6b35a870baf868965c | (i) | possessive on 'its release'; nothing names the thing released |
| train:256402576418 | (i) | passive with no subject: 'by what is it described' |
| train:401080676438 | (i) | verb with no subject: 'when did she release' |
| train:946411911827 | (i) | verb with no subject: 'when did he die' |
| validation:164987485901 | (i) | possessive on 'its result' plus the connective 'and', pointing at text outside the question |
| validation:243469500443 | (iii) | official name of Mauritania: the entity is named, spelling aside |
| validation:335623422839 | (iii) | how the October war ended: the event is named |
| validation:42087476270 | (i) | subject in 'he had to polish it'; no antecedent, and the noun is a typo |
| validation:540027486507 | (i) | subject in 'he mentioned' plus the demonstrative 'that'; neither is bound |
| validation:629621518040 | (i) | possessive on 'her mother'; the person is never named |

## Annotators and agreement

Both annotators are AI agents, and the README says so. Each worked from a byte-identical copy of the instrument, with no team category or reason visible in it. They labelled independently and neither saw the other's row-level labels before finishing. The annotator who labelled second had, however, seen the first annotator's category distribution and their b/c decision rule beforehand: row-level blindness held, the pass was not pristine, and this page does not describe it as a blind one.

Pre-rule reliability: raw agreement 75.0% (15 of 20),
Cohen's kappa 0.539. At n=20 that is a rough check, not a validation:
the interval is wide, and a handful of rows move kappa by roughly 0.1 in either
direction. The counts above are the reconciled set, which is a consensus, not an
agreement measure; the two figures in this paragraph were computed before the
boundary rules were fixed.

## Disagreements, verbatim

5 rows, both label sets and both reasons as written, with no smoothing. The reconciled label follows the category rules fixed after both sets existed; reconciling them changed 3 of annotator A's calls and 2 of annotator B's, and left the other 15 rows exactly as both had them. The pre-rule reliability figures above were computed before those rules.

- a179503969683977e4f88880fb5c79daf279587c
  - annotator A (d): The gold text exists twice in the pool: e5_rr ranks the duplicate (p_1a7e563712d3) first, but scoring credits only the gold id. The question also carries a garbled token ('يديلة'). [corrected after review: this reason is wrong - p_1a7e563712d3 is the gold passage itself, the pool holds no exact-duplicate texts, and the reconciled label stands for a different reason]
  - annotator B (c): "idkhal" (data input) matched passages using idkhal in the physical-insertion sense, plus an opaque token "yadila".
  - reconciled (c): lexical/morphological: the query and the corpus spell or form the same thing differently, including typos in the question
- arabic--6656750768356246625-13
  - annotator A (d): Same-article inference, no duplicate present: top-1 in all four arms is the Georgia (country) lead passage while the gold is the history section of the same article, and the answer word appears in one pool passage only. The list also holds a person named George.
  - annotator B (a): Another pool passage also answers: the Georgia country article at rank 1 by all four arms gives the capital as Tbilisi. Gold is a Tbilisi-history segment. [corrected after review: the rank-1 passage does not name the capital in any spelling, the only pool passage that does is the gold, which is why this row reconciles to (d)]
  - reconciled (d): near-duplicate passages: applies only when two distinct passages genuinely compete as answers
- e610711e1e4ab8921da602f460bd3762d3bf7fde
  - annotator A (c): Word-form collision between 'الرمز' (symbol) and 'الزمر' (mathematical groups), plus grammar-term passages; the question also never says which symbol, and the gold answers it only through the phoenix example inside a dress-history passage.
  - annotator B (b): Definite "the symbol" with no referent: every representation passage is equally plausible.
  - reconciled (c): lexical/morphological: the query and the corpus spell or form the same thing differently, including typos in the question
- validation:243469500443
  - annotator A (d): The gold text exists twice in the pool: e5_rr places the duplicate (p_78b98cd6f6f7) at rank 6, but scoring credits only the gold id; ranks 1 to 5 are other countries' articles. [corrected after review: this reason is wrong - p_78b98cd6f6f7 is the gold passage itself, the pool holds no exact-duplicate texts, and the reconciled label stands for a different reason]
  - annotator B (c): Spelling mismatch: the query writes the country with ta (mawritanya) while the corpus passage uses ta-marbuta form (mawritaniya), so the entity token misses and the phrase "official name" dominates.
  - reconciled (c): lexical/morphological: the query and the corpus spell or form the same thing differently, including typos in the question
- validation:42087476270
  - annotator A (b): Pronoun-only ('he') plus a typo in the question ('اللفة' for 'اللغة'); retrieved unrelated passages (Fatimid era, neutrophils, sophistry, bulldozer).
  - annotator B (c): Typo in the query: "al-laffa" (coil/wrap) instead of "al-lugha" (language), a different lexeme, plus an unnamed referent.
  - reconciled (c): lexical/morphological: the query and the corpus spell or form the same thing differently, including typos in the question

Annotator A's reasons on rows 3, 6, 16 and 17 call a retrieved passage a duplicate of the gold. The pool holds no exact-duplicate texts and in each of those rows the passage cited is the gold itself; the errata are recorded row by row in results/labels/annotator_a_erratum.md, and results/16 is kept byte-identical as submitted.

## Retrieval note

3 of the 20 labelled questions are ones where the reranked e5 arm surfaces the gold in the top 10, at rank 1, rank 6, rank 8, while both arms that define the population miss it (e5 first stage outside the top 10, rrf_rr at rank 34, rank 27, rank 24). That is reranking doing its job: a passage the first stage placed below rank 10 can be promoted by the cross-encoder, and the question is still a failure for the two arms the population is defined on. It is not a scoring error, and 0 of the 20 questions is scored as missing a passage it surfaced. The pool holds no exact-duplicate passages and 76 confirmed near-duplicate pairs covering 139 of 1739 passages. Crediting such a pair as a hit would move Recall@10 by at most 0.0024 on any stage-3 arm and by at most 0.0043 on the published stage-2 baselines, with MRR@10 moving by at most 0.0022. No conclusion and no arm ordering changes, and the headline comparison goes from +0.0357 to +0.0343 with the same interval and sign. The metric is exact-gold, which is what it is defined as, so no credit rule is applied; the per-figure numbers are in the table below.

| Arm | Recall@10, exact-gold | Recall@10, crediting duplicates | Shift | delta R@10 vs e5 first stage (exact -> credited) |
| --- | --- | --- | --- | --- |
| bm25_rr (N=20) | 0.8652 | 0.8676 | +0.0024 | -0.0349 -> -0.0339 |
| e5_rr (N=20) | 0.9128 | 0.9149 | +0.0021 | +0.0127 -> +0.0134 |
| rrf (N=20) | 0.9125 | 0.9142 | +0.0017 | +0.0124 -> +0.0127 |
| rrf_rr (N=20) | 0.9358 | 0.9358 | +0.0000 | +0.0357 -> +0.0343 |
| e5-small first stage | 0.9001 | 0.9015 | +0.0014 | +0.0000 -> +0.0000 |
| bm25 first stage | 0.8422 | 0.8465 | +0.0043 | -0.0579 -> -0.0550 |

Labels: results/15_failure_taxonomy.csv (reconciled set), results/16_taxonomy_annotator_a_raw.csv
(annotator A as submitted) and results/17_taxonomy_annotator_b_raw.csv (annotator B's
independent set). All three share the schema qid, source, gold_rank_bm25,
gold_rank_e5, gold_rank_best_arm, category, reason. The instrument both annotators
worked from, with the retrieved top-10 per arm, is results/labels/.
