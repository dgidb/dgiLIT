"""Opt-in dispatch order for a bounded paper ranking."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sqlite3

from .pmc_store import Store, digest

ELIGIBLE = "status IN ('pending','ready','prepared')"


def load_ranked_pmids(path: Path) -> tuple[str, ...]:
    payload = json.loads(path.read_text())
    pmcids = payload.get("pmcids") if isinstance(payload, dict) else None
    if not isinstance(pmcids, list) or not all(
        isinstance(pmcid, str) and re.fullmatch(r"PMC[0-9]+", pmcid) for pmcid in pmcids
    ):
        raise ValueError("Ranked paper list requires a pmcids array of PMC identifiers")
    return tuple(dict.fromkeys(pmcids))


class RankedDispatch:
    def __init__(self, store: Store, pmcids: tuple[str, ...]) -> None:
        self.store = store
        self.key = "ranked_dispatch_" + digest(pmcids)
        self.ranking = json.dumps(pmcids)

    def next_article(self) -> sqlite3.Row | None:
        db = self.store.db
        previous = self.store.meta(self.key, {"turn": 0, "pmcid": None})
        current = db.execute(f"SELECT * FROM articles WHERE pmcid=? AND {ELIGIBLE}",
                             (previous["pmcid"],)).fetchone()
        if current is not None:
            return current

        turn = previous["turn"]
        ranked = None
        if turn < 4:
            ranked = db.execute(f"""
                SELECT a.* FROM json_each(?) r JOIN articles a ON a.pmcid=r.value
                WHERE {ELIGIBLE} ORDER BY r.key LIMIT 1
                """, (self.ranking,)).fetchone()
        if ranked is not None:
            self.store.set_meta(self.key, {"turn": turn + 1, "pmcid": ranked["pmcid"]})
            return ranked

        # The existing status/pilot index supplies each ordered stream.
        ordinary = []
        for status in ("pending", "ready", "prepared"):
            for pilot in (0, 1):
                row = db.execute("""
                    SELECT * FROM articles WHERE status=? AND pilot=?
                    ORDER BY cohort_year,pmcid LIMIT 1
                    """, (status, pilot)).fetchone()
                if row is not None:
                    ordinary.append(row)
        row = min(ordinary, key=lambda item: (item["cohort_year"] or 0, item["pmcid"]), default=None)
        if row is not None:
            self.store.set_meta(self.key, {"turn": 0, "pmcid": row["pmcid"]})
        return row
