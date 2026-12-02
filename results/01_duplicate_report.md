# Cross-set duplicate and leakage report (hard gate, runs before retrieval)

Dedupe rule: punctuation-stripping normalizer (src/arabic_norm.py); multi-source passages stored once, never excluded.

| Sources | Shared passages | % of first set | % of second set | Qs in first with shared gold | Qs in second with shared gold |
| --- | --- | --- | --- | --- | --- |
| arcd / tydiqa | 2 | 0.43% | 0.24% | 6 | 2 |
| arcd / mlqa | 0 | 0.00% | 0.00% | 0 | 0 |
| tydiqa / mlqa | 0 | 0.00% | 0.00% | 0 | 0 |

Distinct passages per source (multi-source counted once per source): arcd 460, mlqa 439, tydiqa 842
Total unique passages in pool: 1739
Passages appearing in more than one source: 2

## Multi-source passages (disclosed)

- `p_8404c905876d` (arcd, tydiqa) title: مانشستر يونايتد - "نادي مانشستر يونايتد لكرة القدم ويعرف رسمياً باسم مانشستر يونايتد هو نادي كرة قدم إنجليزي يعد من أعرق أندية العالم وأميزها وواحداً من أنجح الفرق الإنجليزية والع..."
- `p_da94751c88f1` (arcd, tydiqa) title: مانشستر يونايتد - "تأسس نادي مانشستر يونايتد في 1 مارس 1878م وكان يسمى النادي آنذاك باسم نويتن هيث "سكة حديد لانكشاير ويوركشاير" وتم تأسيسه من قبل مجموعة من عمال سكة حديد في مانشس..."

## TyDiQA Arabic filter counts (computed from the pinned parquets)

- train: 14805 Arabic rows of 49881 total
- validation: 921 Arabic rows of 5077 total

## Holdout leakage (MLQA Arabic test, untouched)

pool passages also present in the untouched MLQA Arabic test split (holdout), by contributing source: arcd 2, mlqa 0, tydiqa 3
