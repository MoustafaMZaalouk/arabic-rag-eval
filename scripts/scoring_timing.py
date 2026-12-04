import sys, json, random, time, resource, hashlib
sys.path.insert(0,'.')
from src.stage3 import run_stage3 as R, rerank, fusion
corpus, questions = R.load_inputs()
chunks, bm, e5 = R.first_stage_lists(corpus, questions)
rrf = {q['qid']: fusion.rrf([bm[q['qid']], e5[q['qid']]], k_rrf=R.K_RRF, k=R.K_FIRST) for q in questions}
L={'bm25_rr':bm,'e5_rr':e5,'rrf_rr':rrf}
pairs=R.needed_pairs(questions, L, [(a,20) for a in L], chunks)
random.seed(20261202); s=random.sample(pairs,160)
rerank.load_real_reranker(R.MODEL, model_dir=R.MODEL_DIR, batch_size=8)
t=time.perf_counter(); out=rerank._RERANKER(R.MODEL, s) if False else None
fn=rerank._RERANKER
t=time.perf_counter()
sc=[]
for i in range(0,len(s),8): sc.extend(fn(R.MODEL, s[i:i+8]))
dt=time.perf_counter()-t
import numpy as np
cdir=R.CACHE/('%s@%s'%(R.MODEL,rerankers_rev)) if False else None
print(json.dumps({'sample_pairs':len(s),'sampling':'random.seed(20261202) over the 104,454 N=20 pairs, unsorted, batch 8','ms_per_pair':round(1000*dt/len(s),1),'peak_rss_mb':round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,1),'note':'unsorted random batches; length-sorted production scoring was faster on short pairs and slower on long ones (240 longest pairs: 256 ms/pair)'}))
