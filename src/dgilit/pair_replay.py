"""Compare candidate recall on cached text and tags from a PMC checkpoint."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sqlite3
from typing import Any

from .candidate_pairs import local_candidates, mapping_issue
from .pmc_store import digest
from .tagging.models import TaggedTextBlock


def compare(checkpoint: Path, review_db: Path | None = None) -> dict[str, Any]:
    ratings: dict[str, str] = {}
    if review_db is not None:
        review_uri = review_db.resolve().as_uri() + "?mode=ro"
        with sqlite3.connect(review_uri, uri=True) as reviews:
            ratings.update(reviews.execute("SELECT task_id,rating FROM claim_ratings"))
    uri = (checkpoint / "state.sqlite").resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as db:
        db.row_factory = sqlite3.Row
        return _compare(db, checkpoint / "text_cache", ratings)


def _compare(db: sqlite3.Connection, cache: Path, ratings: dict[str, str]) -> dict[str, Any]:
    positives = db.execute("""
        SELECT t.* FROM tasks t JOIN articles a
        ON a.pmcid=t.pmcid AND a.text_hash=t.article_hash
        WHERE json_extract(t.result,'$.interaction')=1
        ORDER BY t.pmcid,t.id
    """).fetchall()
    recovered: dict[str, set[tuple[str, str, str]]] = {"sentence": set(), "adjacent": set()}
    candidate_passages = Counter()
    candidate_ranks = Counter()
    review_reasons = Counter()
    matched = set()
    missing = {}
    for pmcid in sorted({row["pmcid"] for row in positives}):
        try:
            _, blocks = _load_snapshot(db, cache, pmcid)
        except ValueError as error:
            missing[pmcid] = str(error)
            continue
        matched.add(pmcid)
        for block in blocks.values():
            issues = {i: issue for i, mention in enumerate(block.entities)
                      if (issue := mapping_issue(mention, block))}
            review_reasons.update(issues.values())
            for strategy in recovered:
                for pair in local_candidates(block, adjacent=strategy == "adjacent", issues=issues):
                    recovered[strategy].add((pmcid, pair.drug_id, pair.gene_id))
                    candidate_passages[strategy] += 1
                    if strategy == "adjacent":
                        candidate_ranks[pair.cue] += 1
    baseline = [row for row in positives if row["pmcid"] in matched]
    section_task_count = sum(db.execute("""
        SELECT count(*) FROM tasks t JOIN articles a ON a.pmcid=t.pmcid AND a.text_hash=t.article_hash
        WHERE t.pmcid=?
    """, (pmcid,)).fetchone()[0] for pmcid in matched)
    baseline_pairs = {(r["pmcid"], r["drug_id"], r["gene_id"]) for r in baseline}
    verified = {(r["pmcid"], r["drug_id"], r["gene_id"])
                for r in baseline if ratings.get(r["id"]) == "up"}
    reviewed_calls = Counter(ratings.get(r["id"], "unreviewed") for r in baseline)
    return {
        "matched_baseline_ratings": dict(reviewed_calls),
        "matched_verified_pairs": len(verified),
        "baseline_positive_calls": len(positives),
        "baseline_prompt_versions": dict(Counter(json.loads(row["result"]).get("prompt_version")
                                                 for row in positives)),
        "matched_papers": len(matched),
        "excluded_papers": missing,
        "matched_baseline_positive_calls": len(baseline),
        "matched_baseline_pairs": len(baseline_pairs),
        "matched_baseline_tasks": section_task_count,
        "mapping_reviews": dict(review_reasons),
        "adjacent_role_cues": dict(candidate_ranks),
        "strategies": {
            name: {
                "candidate_pairs": len(pairs),
                "candidate_passages": candidate_passages[name],
                "retained_baseline_pairs": len(pairs & baseline_pairs),
                "retained_verified_pairs": len(pairs & verified),
                "lost_verified_pairs": sorted(verified - pairs),
                "lost_baseline_pairs": sorted(baseline_pairs - pairs),
                "new_candidate_pairs": sorted(pairs - baseline_pairs),
            }
            for name, pairs in recovered.items()
        },
    }


def _load_snapshot(
    db: sqlite3.Connection, cache: Path, pmcid: str,
) -> tuple[dict[str, Any], dict[int, TaggedTextBlock]]:
    path = cache / f"{pmcid}.json.gz"
    if not path.is_file():
        raise ValueError("missing_cached_text")
    with gzip.open(path, "rt") as handle:
        article = json.load(handle)
    sections = db.execute("""
        SELECT s.* FROM sections s JOIN articles a
        ON a.pmcid=s.pmcid AND a.text_hash=s.article_hash
        WHERE s.pmcid=? ORDER BY section_index
    """, (pmcid,)).fetchall()
    texts = [section["text"] for section in article["sections"]]
    if [s["section_index"] for s in sections] != list(range(len(texts))) or not texts or any(
        digest(text) != section["text_hash"] for text, section in zip(texts, sections, strict=True)
    ):
        raise ValueError("section_snapshot_mismatch")
    blocks = {}
    for section, text in zip(sections, texts, strict=True):
        entities = [json.loads(row[0]) for row in db.execute(
            "SELECT data FROM entities WHERE section_id=? ORDER BY id", (section["id"],)
        )]
        for entity in entities:
            entity.pop("mapping_review_reason", None)
        blocks[section["section_index"]] = TaggedTextBlock(context=text, entities=entities)
    return article, blocks


def classify(
    checkpoint: Path, output: Path, strategy: str, max_calls: int | None, *, prompt_version: str = "v4",
) -> dict[str, Any]:
    """Run the revised classifier on frozen article text and tags in a separate checkpoint."""
    from dataclasses import replace
    from .pmc import PMCArticle
    from .pmc_pipeline import PMCPipeline, PipelineConfig
    from .pmc_store import now

    if output.exists():
        raise ValueError("Fresh inference requires a new output directory")
    uri = (checkpoint / "state.sqlite").resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as source:
        source.row_factory = sqlite3.Row
        saved = json.loads(source.execute("SELECT value FROM meta WHERE key='config'").fetchone()[0])
        config = replace(PipelineConfig(**saved), prompt_version=prompt_version, pair_strategy=strategy)
        pipeline = PMCPipeline(output, config=config)
        db = pipeline.store.db
        try:
            with pipeline.store.writer_lock():
                pipeline._ensure_models(load_ner=False)
                count = 0
                excluded = {}
                rows = source.execute("""
                    SELECT a.* FROM articles a WHERE EXISTS (
                        SELECT 1 FROM tasks t WHERE t.pmcid=a.pmcid AND t.article_hash=a.text_hash
                        AND json_extract(t.result,'$.interaction')=1
                    ) ORDER BY a.pmcid
                """)
                for row in rows:
                    try:
                        snapshot, blocks = _load_snapshot(source, checkpoint / "text_cache", row["pmcid"])
                    except ValueError as error:
                        excluded[row["pmcid"]] = str(error)
                        continue
                    article = PMCArticle.model_validate(snapshot)
                    pipeline.store.cache_put(article, pipeline.cache_bytes)
                    columns = ["pmcid", "cohort_year", "pmid", "title", "publication_year", "license",
                               "text_hash", "section_count", "coverage"]
                    fields = ",".join(columns)
                    placeholders = ",".join("?" for _ in columns)
                    with db:
                        db.execute(
                            f"INSERT INTO articles ({fields},status,updated_at) VALUES ({placeholders},'ready',?)",
                            (*[row[column] for column in columns], now()),
                        )
                    pipeline._prepare(row, article, saved_tags=blocks)
                    pending = db.execute("""
                        SELECT t.* FROM tasks t LEFT JOIN candidate_cues c ON c.task_id=t.id
                        WHERE t.pmcid=? AND t.status='pending'
                        ORDER BY CASE WHEN ?='ranked' THEN c.rank END DESC, t.id
                    """, (row["pmcid"], strategy)).fetchall()
                    for task in pending:
                        if max_calls is not None and count >= max_calls:
                            break
                        pipeline._classify(task, article)
                        count += 1
                    with db:
                        db.execute("""
                            UPDATE articles SET status=CASE WHEN EXISTS(
                                SELECT 1 FROM tasks WHERE pmcid=? AND status='failed'
                            ) THEN 'complete_partial' ELSE 'complete' END
                            WHERE pmcid=? AND status='prepared' AND NOT EXISTS(
                                SELECT 1 FROM tasks WHERE pmcid=? AND status IN ('pending','running')
                            )
                        """, (row["pmcid"], row["pmcid"], row["pmcid"]))
                pipeline.store.write_status()
                return {
                    "calls": count,
                    "excluded_papers": excluded,
                    "task_status": dict(db.execute("SELECT status,count(*) FROM tasks GROUP BY status")),
                    "accepted": db.execute("""
                        SELECT count(*) FROM tasks WHERE json_extract(result,'$.interaction')=1
                    """).fetchone()[0],
                    "review_required": db.execute("""
                        SELECT count(*) FROM tasks WHERE json_extract(result,'$.review_required')=1
                    """).fetchone()[0],
                }
        finally:
            db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--review-db", type=Path, help="Read curator ratings from the client review database")
    parser.add_argument("--output", type=Path, help="Run fresh inference into this new directory")
    parser.add_argument("--prompt-version", choices=["v4", "v5"],
                        help="Classifier prompt for fresh inference (defaults to v4)")
    parser.add_argument("--strategy", choices=["sentence", "adjacent", "ranked"], default="ranked")
    parser.add_argument("--max-calls", type=int, help="Optional cap for a fresh inference smoke run")
    args = parser.parse_args()
    if args.max_calls is not None and (args.output is None or args.max_calls < 0):
        parser.error("--max-calls requires --output and a nonnegative value")
    if args.prompt_version is not None and args.output is None:
        parser.error("--prompt-version requires --output")
    if args.review_db is not None and args.output is not None:
        parser.error("--review-db applies to the comparison report")
    result = (
        compare(args.checkpoint, args.review_db) if args.output is None
        else classify(args.checkpoint, args.output, args.strategy, args.max_calls,
                      prompt_version=args.prompt_version or "v4")
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
