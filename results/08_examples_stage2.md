# Stage 2 example retrievals

Six deterministic examples: four where dense beats BM25, two where BM25 beats
dense. Each shows question, gold, both rankings.

## Dense beats BM25

### 1. [arcd] كم عدد ولايات الهند؟
- gold: p_367631a4dc79 | BM25 rank: not in top 10 | dense rank: 1
- why it flipped: question and gold passage share 1 normalized tokens; BM25 ranked the gold not in top 10, dense #1

### 2. [mlqa] ماذا قال الناس كانت أسباب الحمل الفاشلة؟
- gold: p_744fa94ade08 | BM25 rank: not in top 10 | dense rank: 1
- why it flipped: question and gold passage share 3 normalized tokens; BM25 ranked the gold not in top 10, dense #1

### 3. [mlqa] ماذا كانت وظيفتها قبل أن تصبح عارضة أزياء؟
- gold: p_08c7e51e85cc | BM25 rank: not in top 10 | dense rank: 1
- why it flipped: question and gold passage share 1 normalized tokens; BM25 ranked the gold not in top 10, dense #1

### 4. [mlqa] عطلة عيد الربيع الروماني دراغوبيت يقوم على ماذا؟
- gold: p_a0e21df858ce | BM25 rank: not in top 10 | dense rank: 1
- why it flipped: question and gold passage share 1 normalized tokens; BM25 ranked the gold not in top 10, dense #1

## BM25 beats dense

### 5. [arcd] من مدير اعمالها الحالى؟
- gold: p_5715e9a19e2d | BM25 rank: 1 | dense rank: not in top 10
- why it flipped: question and gold passage share 4 normalized tokens; BM25 ranked the gold #1, dense not in top 10

### 6. [arcd] ما هو متوسط نمو الناتج المحلي الإجمالي؟
- gold: p_508789bdf32b | BM25 rank: 1 | dense rank: not in top 10
- why it flipped: question and gold passage share 5 normalized tokens; BM25 ranked the gold #1, dense not in top 10
