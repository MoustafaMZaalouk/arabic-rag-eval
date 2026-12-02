import os, time, resource, sys, json
rev="1427fd652930e4ba29e8149678df786c240d8825"; repo="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
import torch
torch.set_num_threads(1)
from transformers import AutoTokenizer, AutoModelForSequenceClassification
rss=lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
print("after imports MB", round(rss()))
t=time.time(); tok=AutoTokenizer.from_pretrained(repo,revision=rev); m=AutoModelForSequenceClassification.from_pretrained(repo,revision=rev,torch_dtype=torch.float32).eval()
print("load s",round(time.time()-t,1),"dtype",next(m.parameters()).dtype,"params",sum(p.numel() for p in m.parameters()),"peak MB after load",round(rss()))
q="ما عاصمة مصر؟"; p=" ".join(["كلمة%d"%i for i in range(400)])
for bs in (1,8,20):
    f=tok([q]*bs,[p]*bs,padding=True,truncation=True,max_length=512,return_tensors="pt")
    with torch.inference_mode():
        t=time.time(); out=m(**f).logits; dt=time.time()-t
    print("batch",bs,"seq",f["input_ids"].shape[1],"sec",round(dt,2),"peak MB",round(rss()))
