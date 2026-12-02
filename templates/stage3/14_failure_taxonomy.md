# Stage 3 failure taxonomy (TEMPLATE - render with measured numbers only)

Population: {{POP_N}} questions where BOTH e5-small (whole arm) and the best
stage-3 arm miss the gold passage in the top 10. Sample: {{SAMPLE_N}}
questions, deterministic (seed 20261202), stratified by source. Labels are
by the team; counts carry an n={{SAMPLE_N}} sample-size caveat - they
describe this sample, not the whole population.

| Category | Count | Share of sample |
| --- | --- | --- |
| (a) gold too narrow | {{CAT_A_N}} | {{CAT_A_PCT}} |
| (b) underspecified question | {{CAT_B_N}} | {{CAT_B_PCT}} |
| (c) lexical/morphological mismatch | {{CAT_C_N}} | {{CAT_C_PCT}} |
| (d) near-duplicate passages | {{CAT_D_N}} | {{CAT_D_PCT}} |
| (e) entity/number confusion | {{CAT_E_N}} | {{CAT_E_PCT}} |
| (f) other | {{CAT_F_N}} | {{CAT_F_PCT}} |

Labels: results/15_failure_taxonomy.csv (qid, source, gold rank per arm,
category, one-line reason).

## Agreement with Moustafa

Moustafa labelled a {{MO_N}}-question subset himself
(results/16_taxonomy_moustafa.csv). Agreement with the team labels:
{{AGREE_PCT}} ({{AGREE_N}} of {{MO_N}}).
