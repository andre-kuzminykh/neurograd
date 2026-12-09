"""The data graph: ingestion, entities, hybrid search, personalized PageRank and agentic GraphRAG."""
from __future__ import annotations

import zipfile

from neuronium.data.graph import norm
from neuronium.data.ingest import chunk_text, heuristic_entities, read_file, relation_name
from neuronium.data.links import bridges
from neuronium.data.rag import ground, is_russian
from neuronium.data.search import rrf

DOC = ("Acme Corp was founded by Jane Roe in 1999. Acme Corp is based in Lisbon.\n\n"
       "Beta Ltd is a supplier of Acme Corp. Beta Ltd was founded by John Smith.")


def test_entities_heuristic_keeps_names_and_drops_sentence_openers() -> None:
    names = [n for n, _ in heuristic_entities("Acme Corp was founded by Jane Roe in Lisbon. Later, Jane Roe moved "
                                               "Acme Corp to Berlin. The NASA team visited.")]
    assert names == ["Acme Corp", "Jane Roe", "Lisbon", "Berlin", "NASA"]
    ru = [n for n, _ in heuristic_entities("Компания Ромашка основана Иваном Петровым. Иван Петров руководит Ромашкой.")]
    assert "Ромашка" in ru and "Иван Петров" in ru and len(ru) == 2  # inflected forms merge into the base form


def test_norm_merges_inflected_names() -> None:
    assert norm("Иваном Петровым") == norm("Иван Петров")
    assert norm("Graphs") == norm("graph")


def test_relation_names_keep_every_word() -> None:
    """Regression: relation names went through slugify, which glued words ("founded_by" → "foundedby") and
    dropped short ones ("Founded By" → "founded"): "X founded_by Y" became "X founded Y", the meaning inverted."""
    assert relation_name("founded_by") == "founded_by"
    assert relation_name("Founded By") == "founded_by"
    assert relation_name("is a supplier of") == "is_a_supplier_of"
    assert relation_name("поставщик для") == "поставщик_для"
    assert relation_name("") == "related" and relation_name(None) == "related"
    assert len(relation_name("word " * 30)) <= 40


def test_a_relation_endpoint_keeps_the_name_it_was_given(make_engine) -> None:
    """Regression (live run): a relation's endpoint that the extractor did not list as an entity was stored
    under its matching key, so the graph showed "indust robot" for "industrial robots"."""
    e, _ = make_engine({"extract": {
        "entities": [{"name": "Acme Corp", "type": "organization", "description": "a robot maker"}],
        "relations": [{"source": "Acme Corp", "relation": "makes", "target": "industrial robots"}]}})
    e.ingest(text="Acme Corp makes industrial robots.", source="acme.txt")
    robots = e.graph.find("industrial robots")[0]
    assert robots["name"] == "industrial robots" and robots["type"] == "other"
    acme = e.graph.find("Acme Corp")[0]
    assert [(nb["edge"], nb["node"]["name"]) for nb in e.graph.neighbors(acme["id"], types=["makes"])] == \
        [("makes", "industrial robots")]


def test_chunking_respects_size_and_overlaps() -> None:
    text = "One sentence here. " * 60 + "\n\n" + "Another paragraph follows. " * 60
    chunks = chunk_text(text, 600, 100)
    assert len(chunks) > 2 and all(len(c) <= 800 for c in chunks)
    assert chunks[1].startswith("…")


def test_read_file_formats(tmp_path) -> None:
    html = tmp_path / "a.html"
    html.write_text("<html><script>x()</script><p>Hello <b>world</b></p></html>")
    assert read_file(html)[0].strip() == "Hello world"
    docx = tmp_path / "b.docx"
    with zipfile.ZipFile(docx, "w") as z:
        z.writestr("word/document.xml", "<w:document><w:p><w:r><w:t>Docx text</w:t></w:r></w:p></w:document>")
    assert "Docx text" in read_file(docx)[0]
    binary = tmp_path / "c.bin"
    binary.write_bytes(b"\x00\x01\x02")
    assert read_file(binary)[0] is None


def test_ingest_builds_the_graph_and_skips_unchanged(engine) -> None:
    rep = engine.ingest(text=DOC, source="acme.txt", title="Acme")
    assert rep["chunks"] == 1 and rep["entities"] >= 4
    stats = engine.graph.stats()
    assert stats["documents"] == 1 and stats["edges"]["mentions"] >= 4 and stats["edges"]["co_occurs"] > 0
    assert engine.ingest(text=DOC, source="acme.txt")["unchanged"] is True
    engine.ingest(text=DOC + " Gamma GmbH joined later.", source="acme.txt")  # changed: replaced, not duplicated
    assert engine.graph.stats()["nodes"]["chunk"] == 1
    acme = engine.graph.find("acme corp")[0]
    linked = {nb["node"]["name"] for nb in engine.graph.neighbors(acme["id"], limit=20)}
    assert {"Jane Roe", "Beta Ltd"} <= linked


def test_ingest_folder_confined_and_reported(engine, tmp_path) -> None:
    folder = tmp_path / "docs"
    (folder / "node_modules").mkdir(parents=True)
    (folder / "a.md").write_text("# Alpha\nAlpha Project is led by Mary Major.")
    (folder / "node_modules" / "skip.md").write_text("Never Read This")
    (folder / "img.png").write_bytes(b"\x89PNG\x00")
    rep = engine.ingest(folder)
    assert rep["files"] == 1 and rep["chunks"] == 1
    assert engine.ingest(folder)["unchanged"] == 1


def _scans(engine) -> list[str]:
    """Count the graph-wide scans for nodes without a vector, the cost that grew with the graph."""
    seen: list[str] = []
    query = engine.store.query

    def counting(sql, params=()):
        if "LEFT JOIN kg_vectors" in sql:
            seen.append(sql)
        return query(sql, params)

    engine.store.query = counting
    return seen


def test_ingesting_a_folder_embeds_once_not_after_every_file(engine, tmp_path) -> None:
    """Regression (benchmarks): every file of a folder ended with a scan of the whole graph for nodes without a
    vector, so ingesting N files cost O(N²): 3,000 Wikipedia passages took 40 s, against 22 s embedded once.
    The folder is now embedded once at the end, and every node still gets its vector."""
    folder = tmp_path / "many"
    folder.mkdir()
    for i in range(6):
        (folder / f"f{i}.md").write_text(f"Project P{i} is led by Person Number{i} in Town{i}.")
    scans = _scans(engine)
    rep = engine.ingest(folder)
    assert rep["files"] == 6 and rep["embedded"] > 0
    assert len(scans) == 1
    missing = engine.store.one("SELECT COUNT(*) AS n FROM kg_nodes n LEFT JOIN kg_vectors v ON v.id=n.id "
                               "WHERE v.id IS NULL")
    assert missing["n"] == 0
    assert engine.search.vector("Project P3 Town3", 3)  # what was ingested is searchable by its vectors


def test_a_search_does_not_rescan_an_unchanged_graph_for_missing_vectors(engine) -> None:
    """Regression (benchmarks): each vector search first scanned the whole graph for nodes without a vector,
    even when nothing had been written since the last pass. Now a pass is skipped until the graph changes."""
    engine.ingest(text=DOC, source="acme.txt")
    scans = _scans(engine)
    for _ in range(3):
        engine.search.hybrid("Acme Corp founder", k=3)
    assert scans == []
    engine.remember("The deploy window is Tuesday 14:00 UTC.")  # a write: the next pass must look again
    assert len(scans) == 1
    assert engine.search.hybrid("deploy window", k=3, types=("note",))[0]["type"] == "note"


def test_a_search_measures_each_stored_vector_once_per_graph_version(engine, monkeypatch) -> None:
    """Regression (benchmarks): every vector query computed the length of every stored vector again, which made
    a hybrid search on 2WikiMultiHopQA's passages 3.8 times slower than with the lengths kept (0.225 s against
    0.059 s per query, the same hits). The lengths are now measured when the vectors are read."""
    import math

    import neuronium.data.graph as graph_module
    import neuronium.data.search as search_module

    engine.ingest(text=DOC, source="acme.txt")
    lengths = {"graph": 0, "search": 0}  # square roots taken where the vectors are read, and per query

    def counting(where: str):
        class Counting:
            def __getattr__(self, name):
                return getattr(math, name)

            @staticmethod
            def sqrt(x):
                lengths[where] += 1
                return math.sqrt(x)

        return Counting()

    monkeypatch.setattr(graph_module, "math", counting("graph"), raising=False)
    monkeypatch.setattr(search_module, "math", counting("search"))
    first = engine.search.hybrid("Acme Corp founder", k=3)
    stored = len(engine.graph.vectors()[0])
    for _ in range(3):
        assert engine.search.hybrid("Acme Corp founder", k=3) == first
    assert stored and lengths == {"graph": stored, "search": 4}  # each vector once; each query its own length
    engine.remember("The deploy window is Tuesday 14:00 UTC.")
    engine.search.hybrid("deploy window", k=3)
    engine.search.hybrid("deploy window", k=3)
    now = len(engine.graph.vectors()[0])
    assert now > stored and lengths == {"graph": stored + now, "search": 6}  # a new version: read and measured once


def test_the_vector_cache_keeps_four_bytes_a_number(engine) -> None:
    """Regression (benchmarks): the cache held each vector as a list of Python floats, 32 bytes a number, so the
    81,000 vectors of a 12,000-passage graph took 2.6 GB and two retrieval runs were killed for lack of memory.
    It holds float32 arrays now, 4 bytes a number — and a vector search runs faster for it."""
    import sys

    engine.ingest(text=DOC, source="acme.txt")
    _, vecs = engine.graph.vectors()
    assert vecs and all(sys.getsizeof(v) < 5 * len(v) + 128 for v in vecs)  # a list: 8 bytes of pointer alone
    assert engine.search.vector("Who founded Acme Corp?")  # and they still answer a query


def _passages(engine, words: list[str]) -> None:
    """Ten passages of six words each: the first holds ``alpha``, the next three ``beta``."""
    filler = ["river", "stone", "lamp", "cloud", "field", "glass", "paper", "tower", "music", "garden"]
    for i in range(10):
        word = "alpha" if i == 0 else "beta" if i <= 3 else filler[i]
        text = " ".join([word] + words[:5])
        engine.graph.upsert("chunk", f"page #{i + 1}", key=f"chunk:page#{i}", text=text, source="pages.txt")


def test_a_passage_scores_the_same_however_many_entities_the_graph_holds(engine) -> None:
    """Regression (benchmarks): BM25 kept one set of statistics for every node type, so the thousands of short
    entity names shrank the average length a passage was measured against (18 words, where passages average 54
    on MuSiQue) and diluted each word's rarity. Searching passages scored 2 to 5 points of recall@5 below plain
    BM25 on the HippoRAG 2 sets (dev fifth). Each type is now scored against its own statistics."""
    _passages(engine, ["one", "two", "three", "four", "five"])
    before = engine.search.bm25("alpha beta", 10, types=("chunk",))
    for i in range(40):  # entity names that never mention the query's words
        engine.graph.upsert("concept", f"Delta {i}", key=f"ent:delta {i}")
    assert engine.search.bm25("alpha beta", 10, types=("chunk",)) == before


def test_a_word_many_entity_names_share_still_singles_out_the_passage_that_has_it(engine) -> None:
    """Regression (benchmarks): one set of statistics for every node type made a word that thirty entity names
    share look common, though a single passage holds it, and the passages with a commoner word ranked first."""
    _passages(engine, ["one", "two", "three", "four", "five"])
    for i in range(30):
        engine.graph.upsert("concept", f"Alpha {i}", key=f"ent:alpha {i}")
    top = engine.search.bm25("alpha beta", 4, types=("chunk",))
    assert engine.graph.node(top[0][0])["name"] == "page #1"  # alpha: one passage in ten; beta: three


def test_a_dense_query_ranks_the_vectors_by_cosine(engine) -> None:
    """A model's embeddings are dense: the search takes their dot product in C where Python has it (3.12 and
    later), and ranks exactly as the cosine does."""
    import zlib

    from neuronium.models.embed import cosine

    class Dense:
        name, offline, dim = "dense-test", False, 32

        def embed(self, texts):
            return [[((zlib.crc32(t.encode()) >> (i % 24)) % 97 + 1) / 97 for i in range(self.dim)] for t in texts]

    engine.graph.embedder = engine.search.embedder = Dense()
    engine.search.min_similarity = 0.0
    engine.ingest(text=DOC, source="acme.txt")
    engine.remember("The deploy window is Tuesday 14:00 UTC.")
    ids, vecs = engine.graph.vectors()
    q = Dense().embed(["Who founded Acme Corp?"])[0]
    expected = sorted(((nid, cosine(q, v)) for nid, v in zip(ids, vecs)), key=lambda x: (-x[1], x[0]))[:5]
    got = engine.search.vector("Who founded Acme Corp?", 5)
    assert [nid for nid, _ in got] == [nid for nid, _ in expected]
    assert all(abs(a - b) < 1e-9 for (_, a), (_, b) in zip(got, expected))


NOTES = ["Zephyr is the codename of the new billing service.",
         "The billing service team keeps the billing service schedule and the service runbook.",
         "Billing service schedule: the billing service runbook and the service team.",
         "Weekly schedule: the team plans the work for the service desk.",
         "Lunch menu for the office: soup, bread and tea.",
         "The parking garage closes at nine in the evening."]


def test_offline_the_vectors_add_to_what_bm25_found_and_do_not_reorder_it(engine) -> None:
    """Regression (benchmarks): the offline embedder knows words, not meanings, yet it voted as BM25's equal, so a
    passage that shared the query's common words passed the only passage naming the rare one. On the HippoRAG 2
    question sets this cost 4 to 9 points of recall@5 against BM25 alone. Offline, the vectors now add only what
    BM25 missed, after BM25's hits."""
    for i, text in enumerate(NOTES):
        engine.graph.upsert("chunk", f"note #{i + 1}", key=f"chunk:note#{i}", text=text, source="notes.txt")
    query = "zephyr billing service schedule"
    lexical = [nid for nid, _ in engine.search.bm25(query, 12, ("chunk",))]
    hits = engine.search.hybrid(query, k=4, types=("chunk",))
    assert [h["id"] for h in hits] == lexical[:4]
    assert hits[0]["name"] == "note #1" and hits[0]["via"] == "bm25+vector"
    rescued = engine.search.hybrid("parkinggarage", k=3, types=("chunk",))  # a run-together word BM25 cannot see
    assert [(h["name"], h["via"]) for h in rescued] == [("note #6", "vector")]


def test_hybrid_search_and_rrf(engine) -> None:
    engine.ingest(text=DOC, source="acme.txt")
    engine.remember("The deploy window is Tuesday 14:00 UTC.")
    hits = engine.search.hybrid("deploy window", k=3, types=("chunk", "note"))
    assert hits[0]["type"] == "note" and "Tuesday" in hits[0]["text"]
    assert rrf([["a", "b"], ["b", "c"]])[0] == "b"


def test_search_finds_nothing_for_an_unrelated_query(engine, tmp_path) -> None:
    """Regression: the vector channel returned its top k for ANY query, so a word no document contains still
    listed "results". A hit now needs a similarity above the floor (0.1 for the offline embedder)."""
    engine.ingest(text=DOC, source="acme.txt")
    engine.remember("The deploy window is Tuesday 14:00 UTC.")
    assert engine.search.hybrid("revenue", k=5) == []
    assert engine.search.hybrid("погода в Москве", k=5) == []
    assert engine.search.hybrid("deploy window", k=5)  # what is there is still found
    from neuronium.engine import Engine

    loose = Engine(tmp_path / "loose", config={"embeddings": {"min_similarity": 0}}, env={})
    loose.ingest(text=DOC, source="acme.txt")
    assert engine.search.vector("foundation", 5) == []  # stray trigrams and collisions stay below the floor
    assert loose.search.min_similarity == 0.0 and loose.search.vector("foundation", 5)  # the floor is configurable
    loose.close()


def test_changing_the_embedder_re_embeds_the_whole_graph(tmp_path) -> None:
    """Regression: after switching embedders, old nodes kept vectors of another size and were silently never
    searched by meaning again (only nodes added later were)."""
    from neuronium.engine import Engine

    home = tmp_path / "ws"
    first = Engine(home, config={"embeddings": {"dim": 64}}, env={})
    first.ingest(text=DOC, source="acme.txt")
    assert first.search.vector("Beta Ltd", 3)
    first.close()
    second = Engine(home, config={"embeddings": {"dim": 128}}, env={})
    hits = second.search.vector("Beta Ltd", 3)
    dims = {r["dim"] for r in second.store.query("SELECT dim FROM kg_vectors")}
    assert hits and dims == {128} and second.store.get_meta("embedder") == "hashing:128"
    second.close()


def test_ppr_reaches_two_hops(engine) -> None:
    g = engine.graph
    a, b, c, d = (g.upsert("concept", n) for n in ("Alpha", "Beta", "Gamma", "Delta"))
    g.link(a, b, "about")
    g.link(b, c, "about")
    g.flush()
    scores = g.ppr({a: 1.0})
    assert scores[b] > scores[c] > 0 and d not in scores


def test_ask_answers_with_citations_offline(engine) -> None:
    engine.ingest(text=DOC, source="acme.txt")
    res = engine.ask("Who founded Acme Corp?")
    assert res["found"] and res["mode"] == "extractive"
    assert "Jane Roe" in res["answer"] and "[1]" in res["answer"]
    assert res["evidence"][0]["source"] == "acme.txt" and res["grounded"] == 1.0


def test_ask_says_when_memory_has_nothing(engine) -> None:
    engine.ingest(text=DOC, source="acme.txt")
    res = engine.ask("What is the capital of Peru?")
    assert not res["found"] and "No answer" in res["answer"] and res["evidence"] == []
    ru = engine.ask("Какая столица Перу?")
    assert not ru["found"] and is_russian(ru["answer"])


def test_ask_with_a_model_uses_rounds_and_checks_citations(make_engine) -> None:
    e, model = make_engine({
        "rag.plan": {"queries": ["supplier of Acme Corp", "Beta Ltd founder"]},
        "rag.judge": [{"sufficient": False, "missing": ["who founded Beta Ltd"], "queries": ["Beta Ltd founded by"]},
                      {"sufficient": True, "missing": [], "queries": []}],
        "rag.answer": "The supplier Beta Ltd was founded by John Smith [1]. The moon is cheese [7].",
    })
    e.ingest(text=DOC, source="acme.txt")
    res = e.ask("Who founded the supplier of Acme Corp?")
    assert res["mode"] == "model" and "John Smith" in res["answer"]
    assert res["invalid_citations"] == [7]  # a citation to evidence that does not exist is flagged
    assert "rag.answer" in model.purposes()


def test_the_answer_keeps_the_source_passage_among_its_evidence(make_engine) -> None:
    """Regression (live run): asked who founded Acme Logistics, GraphRAG gathered nine items and kept the eight
    most similar to the question. Entity descriptions, short and full of the question's words, outranked the
    document's own passage, so the answer cited what the model had written at extraction instead of the source.
    Passages from documents now come first; descriptions fill the slots that are left. (The answer now reads what
    the judge read, up to twelve items, chosen by the same rule.)"""
    from neuronium.data.graph import norm

    e, _ = make_engine({"rag.plan": {"queries": ["Acme Logistics founder", "Roe family holdings and ventures",
                                                 "Acme fleet trucks and board"]},
                        "rag.judge": {"sufficient": True, "missing": "", "next_queries": []},
                        "rag.answer": "Jane Roe founded Acme Logistics [1]."})
    e.ingest(text="Acme Logistics was founded by Jane Roe in 2011 in Rotterdam. The company plans delivery routes "
                  "for retailers across the Netherlands and Belgium, and its fleet grew to forty trucks.",
             source="doc.md")
    for name, kind in [("Jane Roe", "person"), ("Acme Logistics", "organization"), ("Rotterdam", "place"),
                       ("Acme Founders Club", "organization"), ("Acme Logistics founding", "event"),
                       ("Logistics founders", "concept"), ("Roe family", "organization"), ("Acme fleet", "product"),
                       ("Founded companies", "concept"), ("Roe holdings", "organization"),
                       ("Acme Logistics board", "organization"), ("Jane Roe biography", "concept"),
                       ("Acme Logistics trucks", "product"), ("Roe ventures", "organization"),
                       ("Acme Logistics founding year", "event"), ("Founders of logistics firms", "concept")]:
        e.graph.upsert(kind, name, key=f"ent:{norm(name)}",
                       text=f"{name}: tied to who founded Acme Logistics (Jane Roe founded Acme Logistics).")
    res = e.ask("Who founded Acme Logistics?")
    assert len(res["evidence"]) == 12  # a full view: more items than places
    assert any(ev["source"] == "doc.md" for ev in res["evidence"]), [ev["name"] for ev in res["evidence"]]
    assert res["evidence"][0]["source"] == "doc.md"  # the document's own words, first
    assert sum(1 for ev in res["evidence"] if ev["type"] != "chunk") >= 2  # descriptions still fill the rest

def _bridge_corpus(e) -> None:
    """Fourteen reports on Acme Corp that share the question's words, the passage that names its supplier, and the
    passage that says who started the supplier, which shares none of them: the bridge a two-hop answer needs."""
    for i in range(14):
        e.ingest(text=f"Acme Corp report {i}: the founders of Acme Corp met the supplier board in {2000 + i}.",
                 source=f"report-{i}.txt")
    e.ingest(text="Beta Ltd supplies Acme Corp with machine parts.", source="supply.txt")
    e.ingest(text="John Smith started Beta Ltd in 1990 in Leeds.", source="beta.txt")


def _prompts(model, purpose: str) -> list[str]:
    return [c.messages[-1].content for c in model.calls if c.purpose == purpose]


def test_the_judge_sees_what_a_follow_up_query_found(make_engine) -> None:
    """Regression (QA pilot, MuSiQue): the judge was shown the first twelve items gathered, so the hits of its own
    follow-up queries, gathered after the first round's dozens, never reached it: seven questions in ten had the
    judge read the same twelve passages two or three times in a row. Each round now shows it that round's hits."""
    e, model = make_engine({
        "rag.plan": {"queries": ["Acme Corp supplier", "Acme Corp board 2001 2003 2004 2007",
                                 "Acme Corp board 2009 2011 2013"]},
        "rag.judge": [{"sufficient": False, "missing": "who started Beta Ltd", "next_queries": ["Beta Ltd started"]},
                      {"sufficient": True, "missing": "", "next_queries": []}],
        "rag.answer": "John Smith [1]."})
    _bridge_corpus(e)
    res = e.ask("Who founded the supplier of Acme Corp?")
    first = next(ev["data"] for ev in e.events.of_tree(res["run_id"]) if ev["type"] == "rag.round")
    judged = _prompts(model, "rag.judge")
    assert first["total"] > 12  # more than the judge sees at once, as in the pilot
    assert len(judged) == 2 and "John Smith" not in judged[0]
    assert "John Smith started Beta Ltd" in judged[1]


def test_the_answer_is_written_from_the_evidence_the_judge_saw(make_engine) -> None:
    """Regression (QA pilot, 2WikiMultihopQA): the judge read the passage that settled the question and said the
    evidence sufficed, but the answer got eight items chosen again by word overlap with the question. A bridge
    passage shares few of its words, so it was dropped and the answer said the fact was not found. The answer now
    gets what the judge saw."""
    e, model = make_engine({
        "rag.plan": {"queries": ["Beta Ltd started"]},
        "rag.judge": {"sufficient": True, "missing": "", "next_queries": []},
        "rag.answer": "John Smith [1]."})
    _bridge_corpus(e)
    e.ask("Who founded the supplier of Acme Corp?")
    assert "John Smith started Beta Ltd" in _prompts(model, "rag.judge")[0]
    assert "John Smith started Beta Ltd" in _prompts(model, "rag.answer")[0]


def test_what_the_judge_relies_on_stays_in_view(make_engine) -> None:
    """The judge names the items it relies on: they stay in view while the next round's hits come in, and the
    answer gets them first."""
    import re

    def judge(request) -> dict:
        items = dict(re.findall(r"^\[(\d+)\] \([^)]*\)\n(.*)$", request.messages[-1].content, re.M))
        supply = [int(n) for n, body in items.items() if "supplies Acme" in body]
        started = [int(n) for n, body in items.items() if "John Smith started" in body]
        if not started:
            return {"sufficient": False, "relevant": supply, "missing": "who started Beta Ltd",
                    "next_queries": ["Beta Ltd started"]}
        return {"sufficient": True, "relevant": supply + started, "missing": "", "next_queries": []}

    e, model = make_engine({"rag.plan": {"queries": ["who supplies Acme Corp"]}, "rag.judge": judge,
                            "rag.answer": "Beta Ltd [1] was started by John Smith [2]."})
    _bridge_corpus(e)
    res = e.ask("Who founded the supplier of Acme Corp?")
    judged = _prompts(model, "rag.judge")
    assert len(judged) == 2 and all("Beta Ltd supplies Acme Corp" in j for j in judged)
    assert [ev["source"] for ev in res["evidence"][:2]] == ["supply.txt", "beta.txt"]


def test_a_round_with_nothing_new_to_show_does_not_ask_the_judge_again(make_engine) -> None:
    """Regression (QA pilot): 24 of 56 judge calls repeated the previous judge prompt word for word. A round whose
    hits the judge has all seen ends the loop instead of asking it again."""
    e, model = make_engine({
        "rag.plan": {"queries": []},
        "rag.judge": {"sufficient": False, "missing": "more", "next_queries": ["Acme Corp Lisbon"]},
        "rag.answer": "It was not found in memory."})
    e.ingest(text=DOC, source="acme.txt")
    e.ask("Who founded Acme Corp?")
    assert model.purposes().count("rag.judge") == 1


def test_the_judge_reads_a_passage_to_its_end(make_engine) -> None:
    """Regression (QA pilot, 2WikiMultihopQA): ingestion cuts passages of up to 1,200 characters plus a 150-character
    overlap, but the judge and the answer were shown each item cut at 900 — an eighth of the passages lost their
    tail, and a director's birthplace stayed out of sight for three rounds. A passage is now shown whole."""
    e, model = make_engine({"rag.plan": {"queries": []},
                            "rag.judge": {"sufficient": True, "missing": "", "next_queries": []},
                            "rag.answer": "Mary Major [1]."})
    filler = " ".join(f"In {1900 + i} the Acme Corp mill on the river added a new loom and a second shift."
                      for i in range(12))
    e.ingest(text=filler + " Acme Corp was founded by Mary Major.", source="mill.txt")
    e.ask("Who founded Acme Corp?")
    judged, answered = _prompts(model, "rag.judge")[0], _prompts(model, "rag.answer")[0]
    assert len(filler) > 900 and "founded by Mary Major" in judged and "founded by Mary Major" in answered


def test_a_model_answer_that_found_nothing_is_reported_as_not_found(make_engine) -> None:
    """Regression (QA pilot, 2WikiMultihopQA): five answers opened by saying the answer was not found in memory,
    as the answer prompt asks, then cited what they did find on the way — yet the result said found: only the
    engine's own canned sentence counted. An answer whose first sentence says so, citing nothing, is not found;
    one that opens with a cited fact and names a missing detail later answered the question."""
    from neuronium.data.rag import said_not_found

    e, _ = make_engine({"rag.plan": {"queries": []},
                        "rag.judge": {"sufficient": True, "missing": "", "next_queries": []},
                        "rag.answer": "Who founded it was not found in memory. Acme Corp is based in Lisbon [1]."})
    e.ingest(text=DOC, source="acme.txt")
    res = e.ask("Who founded Acme Corp?")
    assert res["found"] is False
    assert said_not_found("В памяти не найдено, кто основал компанию.")
    assert not said_not_found("Jane Roe founded Acme Corp [1]; when it moved was not found in memory.")
    assert not said_not_found("Jane Roe founded Acme Corp [1]. Its revenue was not found in memory.")


def test_grounding_counts_cited_sentences() -> None:
    answer = ("Acme Corp was founded by Jane Roe [1]. The company quietly doubled revenue last year. "
              "Beta Ltd supplies Acme Corp with parts [2].")
    _, check = ground(answer, 2)
    assert abs(check["grounded"] - 2 / 3) < 0.01
    assert check["uncited"] == ["The company quietly doubled revenue last year."]


# == links by name ==============================================================================================

LINKED = {  # a two-hop question: the first passage names the second by its title
    "Lothair II": "Lothair II was a king of Lotharingia. His father was Lothair I. His mother was Ermengarde of "
                  "Tours.",
    "Ermengarde of Tours": "Ermengarde of Tours was a Frankish queen. She died on 20 March 851 at Erstein.",
    "Lothair I": "Lothair I was an emperor of the Franks. He died in 855 at Prüm Abbey.",
    "Tours (film)": "Tours is a 1951 film about a river journey; it was shot in the summer.",
    "Erstein": "Erstein is a commune in the Bas-Rhin department in north-eastern France.",
}


def _linked_engine(make_engine, **memory):
    e, _ = make_engine(config={"model": {"provider": "offline"}, "memory": memory} if memory else
                       {"model": {"provider": "offline"}})
    for title, text in LINKED.items():
        e.ingestor.ingest_text(text, source=title, title=title, embed=False)
    e.graph.flush()
    return e


def test_titles_are_found_longest_first_and_a_question_names_them_whatever_its_case(engine) -> None:
    for title, text in LINKED.items():
        engine.ingestor.ingest_text(text, source=title, title=title, embed=False)
    index = engine.rag.titles
    assert list(index.named(LINKED["Lothair II"])) == ["Lothair II", "Lothair I", "Ermengarde of Tours"]
    assert "Tours" in index.named("He went to Tours.")  # "Tours (film)" is named as "Tours"
    assert list(index.named("When did lothair Ii's mother die?", exact=False)) == []  # a word in lower case
    assert list(index.named("When did Lothair Ii's mother die?", exact=False)) == ["Lothair Ii"]


def test_retrieval_follows_a_name_in_the_best_passage_to_the_next_hop(make_engine) -> None:
    e = _linked_engine(make_engine)
    hits = e.rag.retrieve("When did Lothair II's mother die?", k=3)
    names = [h["name"].split(" #")[0] for h in hits]
    assert names[:2] == ["Lothair II", "Ermengarde of Tours"]  # the question's own name, then where it points
    assert "title" in hits[0]["via"] and "link" in hits[1]["via"]
    # the name in the sentence that shares the question's words ("mother") counts more than the other names of
    # the passage; "Tours" inside "Ermengarde of Tours" is no mention of the film
    chunk = e.graph.by_key("chunk:Lothair II#0")
    scores = bridges("When did Lothair II's mother die?", [(chunk, 1.0)], e.rag.titles, skip=set(), idf={})
    by_name = {e.graph.node(d)["name"]: round(s, 3) for d, s in scores.items()}
    assert set(by_name) == {"Lothair I", "Ermengarde of Tours"}
    assert by_name["Ermengarde of Tours"] > by_name["Lothair I"] == 1.0


def test_a_question_that_names_nothing_is_not_led_by_the_names_in_its_passages(make_engine) -> None:
    e = _linked_engine(make_engine)
    order = [h["id"] for h in e.rag.search.hybrid("when did the queen die", k=5)]
    assert e.rag.follow_names("when did the queen die", order) == (order, [], [])


def test_links_by_name_can_be_turned_off(make_engine) -> None:
    e = _linked_engine(make_engine, links=False)
    hits = e.rag.retrieve("When did Lothair II's mother die?", k=3)
    assert not any("link" in h["via"] or "title" in h["via"] for h in hits)
