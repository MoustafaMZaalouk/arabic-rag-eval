import sys, json
sys.path.insert(0,'.')
from src.stage3 import run_stage3 as R, fusion, rerankers
from tokenizers import Tokenizer
corpus, questions = R.load_inputs()
chunks, bm, e5 = R.first_stage_lists(corpus, questions)
rrf = {q['qid']: fusion.rrf([bm[q['qid']], e5[q['qid']]], k_rrf=R.K_RRF, k=R.K_FIRST) for q in questions}
L={'bm25_rr':bm,'e5_rr':e5,'rrf_rr':rrf}
pairs=R.needed_pairs(questions, L, [(a,20) for a in L], chunks)
tok=Tokenizer.from_file(R.MODEL_DIR+'/tokenizer.json')
mx=rerankers.RERANKERS[R.MODEL]['max_seq_tokens']
n=0;t=0
for q,p in pairs:
    n+=1
    if len(tok.encode(q,p).ids)>mx: t+=1
print(json.dumps({'pairs':n,'over_max':t,'rate':round(t/n,4),'max_seq_tokens':mx}))
