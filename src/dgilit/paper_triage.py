"""Classify retrieved papers and schedule their DGI extraction."""
from __future__ import annotations

from collections.abc import Callable
import json
import re
import sqlite3
from typing import Any

from .foundation_pilot import RUBRIC, final_labels, keyword_hits, needs_full_text, prediction_attempt
from .pmc import PMCArticle
from .pmc_store import ResourceLimit, Store, digest, now
from .qwen import Qwen3JsonClient

LOOKAHEAD = 4


def score_paper(client: Qwen3JsonClient, article: PMCArticle) -> dict[str, Any]:
    citation = {
        "title": article.title or "",
        "abstract": "\n".join(s.text for s in article.sections if s.section_type == "abstract"),
    }
    first = prediction_attempt(client, citation, {})
    second: dict[str, Any] = {}
    if needs_full_text({**citation, "source": None}, first, hybrid=True):
        blocks = {}
        for index, section in enumerate(article.sections, 1):
            label = " ".join(filter(None, (section.section_type, section.parent_label, section.label)))
            if re.search(r"method|material|result|experimental|study design|table", label, re.I):
                blocks[f"section {index} ({label})"] = section.text
        second = prediction_attempt(client, citation, blocks) if blocks else {"status": "no_eligible_sections"}
    study, pair_yield = final_labels(first, second, hybrid=True)
    keywords = keyword_hits(citation)
    hit = pair_yield == "3+"
    return {
        "likely_hit": hit, "reason": "qwen_high_yield" if hit else "skipped",
        "study_type": study,
        "pair_yield": pair_yield, "keyword_hits": keywords,
        "attempts": [{key: value for key, value in attempt.items() if key != "blocks"}
                     for attempt in (first, second) if attempt],
    }


class PaperTriageDispatch:
    def __init__(
        self, store: Store, fetch: Callable[[list[str]], None],
        score: Callable[[PMCArticle], dict[str, Any]], execution_hash: str,
    ) -> None:
        self.store = store
        self.fetch = fetch
        self.score = score
        self.version = digest(["paper-triage-v2-strict", RUBRIC, execution_hash])
        with self.store.db:
            self.store.db.execute("""
                CREATE TABLE IF NOT EXISTS paper_triage (
                    pmcid TEXT NOT NULL, text_hash TEXT NOT NULL, version TEXT NOT NULL,
                    likely_hit INTEGER NOT NULL, decision TEXT NOT NULL,
                    PRIMARY KEY (pmcid, text_hash, version)
                )
            """)

    def _fill(self) -> bool:
        db = self.store.db
        rows = self._eligible(unscored=True)
        pending = []
        if len(rows) < LOOKAHEAD:
            for pilot in (0, 1):
                pending.extend(db.execute("""
                    SELECT pmcid, cohort_year FROM articles WHERE status='pending' AND pilot=?
                    ORDER BY cohort_year,pmcid LIMIT ?
                    """, (pilot, LOOKAHEAD)).fetchall())
            pending.sort(key=lambda row: (row["cohort_year"] or 0, row["pmcid"]))
            if pending:
                try:
                    self.fetch([row["pmcid"] for row in pending[:LOOKAHEAD - len(rows)]])
                except ResourceLimit:
                    if not self._eligible(unscored=True):
                        raise
                rows = self._eligible(unscored=True)

        for row in rows:
            pmcid = row["pmcid"]
            try:
                cached = self.store.cache_get(pmcid)
                if cached is None:
                    raise ValueError("Retrieved text is missing from the cache")
                decision = self.score(PMCArticle.model_validate(cached))
            except (ValueError, RuntimeError, OSError) as error:
                decision = {"likely_hit": False, "reason": "triage_failed", "error": str(error)}
            with db:
                db.execute("INSERT INTO paper_triage VALUES (?,?,?,?,?)",
                           (pmcid, row["text_hash"], self.version, decision["likely_hit"], json.dumps(decision)))
                if not decision["likely_hit"]:
                    db.execute("UPDATE articles SET status='triage_skipped', updated_at=? WHERE pmcid=?",
                               (now(), pmcid))
            print(f'Paper triage {pmcid}: {decision["reason"]}', flush=True)
        return bool(rows or pending)

    def _eligible(self, *, unscored: bool) -> list[sqlite3.Row]:
        condition = "t.pmcid IS NULL" if unscored else "t.likely_hit=1"
        rows = []
        for status in ("prepared", "ready"):
            for pilot in (0, 1):
                rows.extend(self.store.db.execute(f"""
                    SELECT a.* FROM articles a LEFT JOIN paper_triage t
                      ON t.pmcid=a.pmcid AND t.text_hash=a.text_hash AND t.version=?
                    WHERE a.status=? AND a.pilot=? AND {condition}
                    ORDER BY a.cohort_year,a.pmcid LIMIT ?
                    """, (self.version, status, pilot, LOOKAHEAD)).fetchall())
            if rows:
                break
        return sorted(rows, key=lambda row: (row["cohort_year"] or 0, row["pmcid"]))[:LOOKAHEAD]

    def next_article(self) -> sqlite3.Row | None:
        while True:
            accepted = self._eligible(unscored=False)
            if accepted:
                return accepted[0]
            if not self._fill():
                return None
            self.store.write_status()
