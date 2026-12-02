import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from stage3.sampling import *
from stage3.rerankers import RERANKERS, DROPPED_RERANKERS

def items():
    return [("arcd:%d" % i, "arcd") for i in range(300)] + [("tydiqa_ar:%d" % i, "tydiqa_ar") for i in range(150)] + [("mlqa_ar:%d" % i, "mlqa_ar") for i in range(50)]

def test_size_and_strata():
    s = stratified_sample(items(), 100)
    assert len(s) == 100
    c = {}
    for _, src in s: c[src] = c.get(src, 0) + 1
    assert c == {"arcd": 60, "tydiqa_ar": 30, "mlqa_ar": 10}

def test_deterministic_and_order_free():
    a = stratified_sample(items(), 100); b = stratified_sample(list(reversed(items())), 100)
    assert a == b

def test_subset_inside_sample():
    s = stratified_sample(items(), 100); m = moustafa_subset(s)
    assert len(m) == 20 and set(m) <= set(s)

def test_small_pool_takes_all():
    assert len(stratified_sample(items()[:10], 100)) == 10

def test_agreement():
    a = {"q%d" % i: "a_gold_too_narrow" for i in range(10)}
    b = dict(a); b["q0"] = "f_other"
    r = agreement(a, b)
    assert r["n"] == 10 and abs(r["raw"] - 0.9) < 1e-9
    assert agreement(a, a)["raw"] == 1.0

def test_reranker_registry():
    r = RERANKERS["mmarco-mMiniLMv2-L12-H384-v1"]
    assert len(r["revision"]) == 40 and r["license"] == "Apache-2.0"
    assert all("reason" in v for v in DROPPED_RERANKERS.values())
