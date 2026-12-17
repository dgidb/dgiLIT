import csv
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import pytest
from wags_llm.client.exceptions import LLMJsonDecodeError

from dgilit import foundation_pilot as pilot


def paper(number, source="screen", sparse=False):
    return {"pmcid": f"PMC{number}", "title": "Compound library" if source == "screen" else "Research",
            "abstract": "drug " * (50 if sparse else 100), "abstract_words": 50 if sparse else 100,
            "source": source}


def test_sample_and_read_only_source(tmp_path):
    papers = [paper(i, source, i < start + 15) for source, start in (("screen", 100), ("random", 200))
              for i in range(start, start + 60)]
    queue = tmp_path / "papers.jsonl"
    queue.write_text("\n".join(json.dumps({"citation": p}) for p in papers))
    checkpoint = tmp_path / "state.sqlite"
    with sqlite3.connect(checkpoint) as db:
        db.execute("CREATE TABLE paper_citations (pmcid, source)")
        db.executemany("INSERT INTO paper_citations VALUES (?,?)", [(p["pmcid"], p["source"]) for p in papers])
    before = checkpoint.read_bytes()
    manifest = pilot.prepare(queue, checkpoint, tmp_path / "sample")
    smoke = pilot.prepare(queue, checkpoint, tmp_path / "smoke", smoke=True)
    assert manifest["papers"] == pilot.pick_papers(list(reversed(papers)))
    assert sum(p["abstract_words"] < 100 for p in manifest["papers"]) == 13
    assert not {p["pmcid"] for p in manifest["papers"]} & {p["pmcid"] for p in smoke["papers"]}
    assert checkpoint.read_bytes() == before


def prediction(category="unknown", block="title", quote="Compound library"):
    evidence = {"block": block, "quote": quote}
    return {"study_type": "large_screen", "pair_yield": category, "study_evidence": evidence,
            "yield_evidence": None if category == "unknown" else evidence,
            "pairs": [{"drug": "drug", "gene": f"gene{i}", "evidence": evidence}
                      for i in range(3 if category == "3+" else 0)]}


class FakeClient:
    last_generation_stats = {"prompt_tokens": 25, "generation_tokens": 10}

    def __init__(self):
        self.calls = []

    def prompt_tokens(self, system, prompt, schema):
        return len(prompt)

    def invoke_json(self, system, prompt, schema):
        self.calls.append(json.loads(prompt))
        return SimpleNamespace(parsed_json=prediction())


def test_quote_pair_validation_and_prompt_limit():
    result = pilot.Prediction.model_validate(prediction("3+"))
    result.verify({"title": "Compound library screen"})
    with pytest.raises(ValueError, match="absent"):
        result.verify({"title": "Unrelated"})
    data = prediction("3+")
    data["pairs"][0]["gene"] = " GENE1 "
    with pytest.raises(ValueError, match="distinct"):
        pilot.Prediction.model_validate(data)
    blocks, truncated = pilot.fit_blocks(FakeClient(), {}, {"title": "Screen"},
                                        {"table 1": "A" * 30000, "results": "B" * 10000})
    assert len(pilot.format_blocks(blocks)) <= pilot.MAX_PROMPT_TOKENS
    assert set(truncated) == {"table 1", "results"}


def test_retry_full_with_missing_abstract_and_resume(tmp_path):
    record = paper(1)
    record["abstract"] = ""
    pilot.make_manifest(tmp_path, [record], "smoke", "fixture")
    client = FakeClient()

    def invalid(system, prompt, schema):
        client.calls.append(prompt)
        raise LLMJsonDecodeError("invalid JSON")

    client.invoke_json = invalid
    transport = SimpleNamespace(request=lambda *args, **kwargs: b"<article-set/>")
    pilot.classify(tmp_path, lambda: client, transport, "test")
    assert len(client.calls) == 1
    assert pilot.read_json(tmp_path / "predictions/PMC1-full.json")["status"] == "full_text_unavailable"
    assert pilot.collect_predictions(tmp_path, [record])["PMC1"]["final"] == ("unknown", "unknown")
    pilot.classify(tmp_path, lambda: pytest.fail("Resumed model call"), transport, "test")
    with pytest.raises(ValueError, match="settings changed"):
        pilot.classify(tmp_path, lambda: client, transport, "changed")


def test_pmc_extracts_methods_and_table():
    text = b"""<article-set><article><body><sec sec-type="methods"><title>Methods</title>
    <p>We screened compounds.</p><table-wrap><caption><p>Kinase panel</p></caption><table>
    <tr><td>Drug A</td><td>Gene B</td></tr></table></table-wrap></sec></body></article></article-set>"""
    blocks = pilot.fetch_full_text(SimpleNamespace(request=lambda *args, **kw: text), "PMC1")
    assert "Drug A | Gene B" in blocks["table 1"]
    assert any("We screened compounds." in value for key, value in blocks.items() if key.startswith("section"))


def test_evaluation_compares_equal_budget_and_only_verified_hits(tmp_path):
    papers = [paper(i, "screen" if i < 30 else "random") for i in range(60)]
    pilot.make_manifest(tmp_path, papers, "pilot", "fixture")
    reviews = tmp_path / "labels.csv"
    with reviews.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=pilot.REVIEW_COLUMNS)
        writer.writeheader()
        for i, p in enumerate(papers):
            writer.writerow({"pmcid": p["pmcid"], "study_type": "other" if i < 30 else "large_screen",
                             "pair_yield": "0" if i < 30 else "3+",
                             "study_evidence_location": "Methods", "yield_evidence_location": "Table 1",
                             "example_pairs": "" if i < 30 else "A|X\nB|Y\nC|Z"})
    directory = tmp_path / "predictions"
    directory.mkdir()
    for i, p in enumerate(papers):
        pmcid = p["pmcid"]
        pilot.write_json(directory / f"{pmcid}-abstract.json", {"prediction": prediction()})
        pilot.write_json(directory / f"{pmcid}-full.json", {"prediction": prediction("0" if i < 30 else "3+")})
    report = pilot.evaluate(tmp_path, reviews)
    assert report["passed"]
    assert report["rankings"]["escalated"]["verified_high_yield"] == 20
    assert all(len(r["top_20"]) == 20 for r in report["rankings"].values())
    assert report["unknowns_resolved_correctly"]["pair_yield"] == 60


def test_hybrid_escalates_keyword_zero_and_keeps_missing_text_unknown() -> None:
    screened = paper(1)
    first = {"prediction": prediction("0")}
    assert not pilot.needs_full_text(screened, first, hybrid=False)
    assert pilot.needs_full_text(screened, first, hybrid=True)
    assert not pilot.needs_full_text(paper(2, "random"), first, hybrid=True)
    full = {"status": "full_text_unavailable", "prediction": None}
    assert pilot.final_labels(first, full, hybrid=True) == ("large_screen", "unknown")
    assert pilot.final_labels(first, {"prediction": prediction("3+")}, hybrid=True)[1] == "3+"


def test_hybrid_interleaves_and_records_source_ranks() -> None:
    papers = [paper(1), paper(2), paper(3, "random"), paper(4, "random")]
    predictions = {p["pmcid"]: {"final": ("other", label)}
                   for p, label in zip(papers, ("1–2", "0", "3+", "unknown"))}
    ranking = pilot.hybrid_ranking(papers, predictions)
    assert ranking["pmcids"] == ["PMC1", "PMC3", "PMC2", "PMC4"]
    assert ranking["source_ranks"]["keyword"]["PMC2"] == 2
    assert ranking["source_ranks"]["qwen"]["PMC3"] == 1


def test_background_triage_uses_cached_results_to_recheck_keyword_zero() -> None:
    from dgilit.paper_triage import score_paper
    from dgilit.pmc import PMCArticle
    from dgilit.pubmed import PubMedArticleSection

    client = FakeClient()
    original = client.invoke_json

    def respond(system: str, prompt: str, schema: dict) -> SimpleNamespace:
        original(system, prompt, schema)
        return SimpleNamespace(parsed_json=prediction("3+" if len(client.calls) == 2 else "0"))

    client.invoke_json = respond
    paper = PMCArticle(
        pmcid="PMC1", title="Compound library",
        sections=[PubMedArticleSection(text="Cached experimental results.", section_type="results")],
    )
    result = score_paper(client, paper)
    assert result["reason"] == "qwen_high_yield"
    assert len(client.calls) == 2
    assert "Cached experimental results." in client.calls[-1].values()


def test_background_triage_keyword_match_alone_is_not_a_hit() -> None:
    from dgilit.paper_triage import score_paper
    from dgilit.pmc import PMCArticle

    record = score_paper(FakeClient(), PMCArticle(pmcid="PMC1", title="Compound library"))
    assert record["keyword_hits"] == 1
    assert record["pair_yield"] == "unknown"
    assert not record["likely_hit"]
