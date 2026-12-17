from pathlib import Path

from dgilit.pmc_store import Store
from dgilit.ranked_extraction import RankedDispatch, load_ranked_pmids


def test_resume_dispatch_and_fall_back(tmp_path: Path) -> None:
    path = tmp_path / "ranking.json"
    path.write_text('{"pmcids":["PMC99","PMC2","PMC2","PMC3","PMC4","PMC5","PMC6"]}')
    ranked = load_ranked_pmids(path)
    assert len(ranked) == 6
    store = Store(tmp_path / "checkpoint", {})
    with store.db:
        store.db.executemany("INSERT INTO articles(pmcid,cohort_year) VALUES(?,?)",
                             ((f"PMC{i}", 2020) for i in range(1, 8)))
    for expected in ("PMC2", "PMC3", "PMC4", "PMC5", "PMC1", "PMC6", "PMC7"):
        row = RankedDispatch(store, ranked).next_article()
        assert row is not None and row["pmcid"] == expected
        resumed = RankedDispatch(store, ranked).next_article()
        assert resumed is not None and resumed["pmcid"] == expected
        with store.db:
            store.db.execute("UPDATE articles SET status='complete' WHERE pmcid=?", (expected,))
    assert RankedDispatch(store, ranked).next_article() is None
