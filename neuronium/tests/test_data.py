"""The data graph: ingestion, entities, hybrid search, personalized PageRank and agentic GraphRAG."""
from __future__ import annotations

import zipfile

from neuronium.data.graph import norm
from neuronium.data.ingest import chunk_text, heuristic_entities, read_file, relation_name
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
    Passages from documents now come first; descriptions fill the slots that are left."""
    from neuronium.data.graph import norm

    e, _ = make_engine({"rag.plan": {"queries": ["Acme Logistics founder", "Jane Roe company"]},
                        "rag.judge": {"sufficient": True, "missing": "", "next_queries": []},
                        "rag.answer": "Jane Roe founded Acme Logistics [1]."})
    e.ingest(text="Acme Logistics was founded by Jane Roe in 2011 in Rotterdam. The company plans delivery routes "
                  "for retailers across the Netherlands and Belgium, and its fleet grew to forty trucks.",
             source="doc.md")
    for name, kind in [("Jane Roe", "person"), ("Acme Logistics", "organization"), ("Rotterdam", "place"),
                       ("Acme Founders Club", "organization"), ("Acme Logistics founding", "event"),
                       ("Logistics founders", "concept"), ("Roe family", "organization"), ("Acme fleet", "product"),
                       ("Founded companies", "concept"), ("Roe holdings", "organization"),
                       ("Acme Logistics board", "organization"), ("Jane Roe biography", "concept")]:
        e.graph.upsert(kind, name, key=f"ent:{norm(name)}",
                       text=f"{name}: tied to who founded Acme Logistics (Jane Roe founded Acme Logistics).")
    res = e.ask("Who founded Acme Logistics?")
    assert len(res["evidence"]) == 8
    assert any(ev["source"] == "doc.md" for ev in res["evidence"]), [ev["name"] for ev in res["evidence"]]
    assert res["evidence"][0]["source"] == "doc.md"  # the document's own words, first
    assert sum(1 for ev in res["evidence"] if ev["type"] != "chunk") >= 2  # descriptions still fill the rest

def test_grounding_counts_cited_sentences() -> None:
    answer = ("Acme Corp was founded by Jane Roe [1]. The company quietly doubled revenue last year. "
              "Beta Ltd supplies Acme Corp with parts [2].")
    _, check = ground(answer, 2)
    assert abs(check["grounded"] - 2 / 3) < 0.01
    assert check["uncited"] == ["The company quietly doubled revenue last year."]
