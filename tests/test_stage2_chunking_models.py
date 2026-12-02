import pytest
from src.stage2 import chunking as C, models as M

W = lambda n, p="ك": " ".join(f"{p}{i}" for i in range(n))
corp = lambda **kw: {k: {"doc_id": k, "text": v} for k, v in kw.items()}

def norm(s): return " ".join(s.split())

def test_arms_and_unknown_arm():
    assert C.ARMS == ["whole", "window200", "sentence200"]
    with pytest.raises(ValueError):
        C.chunk_passage("a b", "nope")

def test_whole_is_the_passage():
    t = "نص قصير"
    assert C.chunk_passage(t, "whole") == [t]

def test_windows_overlap_and_end():
    cs = C._FN["window200"]("d", W(450))
    assert [c["start_word"] for c in cs] == [0, 100, 200, 300] and cs[-1]["start_word"] + cs[-1]["n_words"] == 450
    assert cs[0]["start_word"] + cs[0]["n_words"] - cs[1]["start_word"] == 100
    assert len(C.chunk_passage(W(150), "window200")) == 1

@pytest.mark.parametrize("n", [1, 199, 200, 201, 300, 301, 450, 1000])
@pytest.mark.parametrize("arm", ["window200", "sentence200"])
def test_cover_any_length(n, arm):
    C.assert_chunks("d", W(n), C._FN[arm]("d", W(n)))

def test_sentences_pack_cap_and_arabic_marks():
    text = ". ".join(W(60, p=f"s{k}_") for k in range(7)) + "."
    cs = C._FN["sentence200"]("d", text)
    assert all(c["n_words"] <= 200 for c in cs) and len(cs) >= 2
    t2 = "من هو؟ هو صحفي.\nثم ذهب إلى المدينة"
    assert len(C.chunk_passage(t2, "sentence200")) == 1
    assert [c["n_words"] for c in C._FN["sentence200"]("d", W(450))] == [200, 200, 50]

def test_build_corpus_gold_all_chunks_collapse():
    corpus = corp(d1=W(450), d2=W(30, "y"))
    chunks, parent_of = C.build_chunk_corpus(corpus, "window200")
    assert set(parent_of.values()) == {"d1", "d2"} and chunks[next(iter(chunks))]["parent_doc_id"] in corpus
    q = [{"qid": "q1", "gold_doc_ids": ["d1"], "source": "s", "answers": ["ك5"]}]
    g = C.gold_chunk_ids(q, chunks, parent_of)
    assert len(g["q1"]) == 4 and all(parent_of[i] == "d1" for i in g["q1"])
    assert C.collapse_to_docs(["d2#window200:0", "d1#window200:2", "d1#window200:0"]) == ["d2", "d1"]

def test_whole_arm_one_chunk_per_passage():
    corpus = corp(a="x y", b="z w")
    chunks, parent_of = C.build_chunk_corpus(corpus, "whole")
    assert len(chunks) == 2

def test_gold_missing_fails():
    with pytest.raises(AssertionError):
        C.gold_chunk_ids([{"qid": "q", "gold_doc_ids": ["missing"]}], {}, {})

def test_assert_chunks_catches_bad_chunk():
    cs = C._FN["window200"]("d", W(450)); cs[1]["text"] = "wrong"
    with pytest.raises(AssertionError):
        C.assert_chunks("d", W(450), cs)

def test_answer_survival():
    chunks, parent_of = C.build_chunk_corpus(corp(d1=W(450)), "window200")
    q = [{"qid": "a", "gold_doc_ids": ["d1"], "source": "s", "answers": ["ك150 ك151"]},
         {"qid": "b", "gold_doc_ids": ["d1"], "source": "s", "answers": ["ك5 ك399"]}]
    assert C.answer_survival(q, chunks, parent_of, norm)["s"] == {"questions": 2, "answer_inside_a_gold_chunk": 1}

def test_models_contract():
    assert M.list_models() is M.MODELS
    need = {"hf_id", "revision", "license", "license_url", "dim", "query_prefix", "passage_prefix", "max_seq_tokens", "notes"}
    for k, m in M.MODELS.items():
        assert set(m) == need and len(m["revision"]) == 40 and m["license"] == "MIT"
    assert M.MODELS["multilingual-e5-small"]["query_prefix"] == "query: "
    assert M.MODELS["multilingual-e5-base"]["passage_prefix"] == "passage: "
    assert "bge-m3" not in M.MODELS and "RAM" in M.DROPPED["bge-m3"]["reason"]
    k1 = M.cache_key("multilingual-e5-small", "query", "x")
    assert k1 != M.cache_key("multilingual-e5-small", "passage", "x") != M.cache_key("multilingual-e5-base", "passage", "x")
    assert k1 == M.cache_key("multilingual-e5-small", "query", "x")

def test_three_chunks_in_top10_take_one_rank():
    ranked = ["d1#window200:0", "d1#window200:1", "d1#window200:2",      # one passage, 3 chunks, ranks 1-3 at chunk level
              "d2#window200:0", "d3#window200:0", "d4#window200:0", "d5#window200:0",
              "d6#window200:0", "d7#window200:0", "d8#window200:0"]      # 10 chunk entries
    docs = C.collapse_to_docs(ranked)
    assert docs == ["d1", "d2", "d3", "d4", "d5", "d6", "d7", "d8"]      # d1 occupies exactly 1 rank
    assert C.top_k_passages(ranked, 10) == docs                           # only 8 distinct passages exist in the list
    assert C.top_k_passages(ranked, 3) == ["d1", "d2", "d3"]              # k counts passages, not chunks
    assert docs.index("d2") == 1                                          # later passages move up one rank per collapsed chunk

def test_long_passage_ids():
    corpus = corp(short=W(50), long=W(450), mid=W(200))
    assert C.long_passage_ids(corpus) == {"long"}
    assert C.long_passage_ids(corp(a=". ".join(W(150, "a") for _ in range(2)) + ".")) == {"a"}
