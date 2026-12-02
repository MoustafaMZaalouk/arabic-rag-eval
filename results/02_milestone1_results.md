# Milestone 1 results: BM25 baseline over the gold-passage pool

Pool: union of the gold passages of the three evaluation sets only (see README: this setting overestimates open-domain retrieval).

| Set | Questions | Recall@5 | Recall@10 | MRR@10 | shared-gold (info) |
| --- | --- | --- | --- | --- | --- |
| arcd | 1395 | 0.8129 | 0.8667 | 0.6645 | 6 |
| mlqa | 517 | 0.6325 | 0.6925 | 0.5192 | 0 |
| tydiqa | 921 | 0.8599 | 0.8893 | 0.7888 | 2 |
| **pooled** | 2833 | 0.7953 | 0.8422 | 0.6784 | 8 |
