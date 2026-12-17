# Direct paper classification pilot

Run from the foundation worktree. Keep predicted labels away from the curator
until they finish `review.csv`. The source queue and SQLite checkpoint are
read-only inputs. Use native Apple Silicon Python on a Mac with Metal access.
Install the existing Qwen extra if needed.

```sh
export PYTHONPATH=src
source_dir=../dgiLIT/data/pmc_last10years_2016-11-03_2026-11-03
pilot_dir=/private/tmp/dgilit-foundation-one

python -m dgilit.foundation_pilot --output "$pilot_dir/smoke" prepare --smoke \
  --queue "$source_dir/paper-reviews.jsonl" --checkpoint "$source_dir/state.sqlite"
python -m dgilit.foundation_pilot --output "$pilot_dir/smoke" classify

python -m dgilit.foundation_pilot --output "$pilot_dir/pilot" prepare \
  --queue "$source_dir/paper-reviews.jsonl" --checkpoint "$source_dir/state.sqlite"
python -m dgilit.foundation_pilot --output "$pilot_dir/pilot" classify
python -m dgilit.foundation_pilot --output "$pilot_dir/pilot" evaluate \
  --reviews "$pilot_dir/pilot/review.csv"
```

The three smoke papers fall outside the 60-paper evaluation set. Inspect
the smoke predictions and evidence in the `predictions/` directory. Freeze
the rubric before scoring the evaluation set. Rerun `classify` to resume an
interrupted run with the same model revision and settings.

## Curator labels

Use the original work described in the paper. Open it through the PMC link
and inspect the methods, results, and available tables or supplements.

- **Study type.** Use `large_screen` for original systematic screening or
  profiling of at least 10 distinct compounds or 10 distinct genes or gene
  products under a common design. Count distinct entities. Use
  `focused_experimental` for original tests of a specific drug–gene
  hypothesis with selected compounds or genes. A paper that reports its
  own qualifying screen plus follow-up qualifies as a large screen. Use
  `other` for designs that fit neither category, or `unknown` if the
  design cannot be determined.
- **Pair yield.** Use `0`, `1–2`, `3+`, or `unknown`. Count distinct named
  pairs with direct experimental evidence or experimental evidence linking
  a specific gene perturbation to a drug response. Repeated doses, variants,
  or assays for the same pair count once. Use `0` only for a confirmed zero.
  Incomplete evidence can warrant `unknown`.
- **Examples and evidence.** Record a section, table, or supplement for each
  known label. Enter one `drug | gene` per line in `example_pairs`. Enter
  exactly three distinct examples for `3+`, the verified one or two for
  `1–2`, and leave examples blank for `0` or `unknown`.

The report compares the keyword baseline and both model passes at the same
20-paper budget. If the escalated ranking passes the pilot threshold, score
the remaining queue and produce a blinded follow-up audit.

```sh
python -m dgilit.foundation_pilot --output "$pilot_dir/pilot" advance \
  --queue "$source_dir/paper-reviews.jsonl" --checkpoint "$source_dir/state.sqlite"
```

This saves `ranked.json` and an `audit.csv` with up to ten newly scored
papers in each of the high-yield, lower-yield, and uncertain groups.

## Hybrid follow-up

Use a new output directory. The hybrid batch selects 60 papers outside the
original evaluation sample and escalates abstract zeros from keyword hits.
Review the new CSV before opening predictions. The evaluation compares the
hybrid with keywords at 20 papers and requires at least two additional hits
within 30 minutes of inference.

```sh
hybrid_dir="$pilot_dir/hybrid"
python -m dgilit.foundation_pilot --output "$hybrid_dir" prepare --hybrid \
  --queue "$source_dir/paper-reviews.jsonl" --checkpoint "$source_dir/state.sqlite"
python -m dgilit.foundation_pilot --output "$hybrid_dir" classify
python -m dgilit.foundation_pilot --output "$hybrid_dir" evaluate --reviews "$hybrid_dir/review.csv"
python -m dgilit.foundation_pilot --output "$hybrid_dir" export-hybrid
python -m dgilit.pmc_cli run --output /path/to/checkpoint \
  --ranked-papers "$hybrid_dir/hybrid-ranking.json"
```

Ranked dispatch applies to the full extraction phase when the flag is present.
Use the same ranking file on resume to retain its position in the dispatch cycle.
Claim Explorer opens on **Evidence checked**. Use **All claims** to browse the
full positive-claim feed.

## Automatic background triage

Start the normal extractor from the repository root with `--paper-triage`.
It runs after discovery and text retrieval, before entity tagging and
drug–gene interaction evaluation. This mode skips the initial extraction
pilot so every newly evaluated paper passes the gate. It uses the
checkpoint's discovered papers and cached text directly. The pilot workflows
above cover manual review and optional ranking exports.

```sh
PYTHONPATH="$PWD/src" python -m dgilit.pmc_cli run --output /path/to/checkpoint \
  --detach --paper-triage
```

### Inputs and decisions

- **Model.** Triage reuses the run's loaded Qwen client. The default is
  `mlx-community/Qwen3-14B-4bit` on Apple Metal. It uses the same paper-level
  rubric as the pilot, with no additional training step. Qwen reports study
  type and estimated yield as `0`, `1–2`, `3+`, or `unknown`. A known label
  needs a quotation that matches the supplied text. A `3+` result needs
  three distinct experimentally tested drug–gene examples.
- **Evidence.** The first pass reads the title and abstract. Unknown labels,
  invalid responses, and keyword hits assigned an abstract zero trigger a
  second pass when matching sections are available in the cached article.
  These include methods, results, and sections labeled as tables. The model
  input is capped at 8,192 tokens. The background pass uses cached text and
  does not make a separate retrieval request for supplemental files.
- **Extraction gate.** A validated `3+` proceeds to DGI evaluation.
  Screening keywords, such as “compound library” or “kinase profiling,” can
  trigger a closer look at the cached text. They are insufficient to pass
  the gate. Lower yields, unknown outcomes, and scoring failures receive
  the article status `triage_skipped`.

### Scheduling and records

The classifier looks ahead at up to four papers at a time and continues
scanning when a batch yields no hits. Resume with `--paper-triage` to reuse
saved decisions, including skipped papers. The cache can evict their text
when it needs space. A run without the flag makes skipped papers eligible
for ordinary extraction again.

The checkpoint's `paper_triage` table records `likely_hit`, a decision
reason, the predicted study type and yield, and per-pass outcomes and
timings. Decisions are keyed by PMCID, retrieved text hash, and triage
version. The `paper_triage` object in `status.json` reports `passed` for
papers classified as likely hits and `deferred` for papers whose saved
decisions did not pass the gate. Each paper contributes at most one
decision for its current text. The browser's **Evidence checked** view uses source-quote checks
and curator assessments independently of paper priority.

### What the pilot established

In the [60-paper pilot notebook](../notebooks/foundation_model_paper_pilot.ipynb),
keywords, abstract-only Qwen, and Qwen with full-text follow-up each surfaced
4 of 7 reviewer-labeled high-yield papers in their top 20. Keywords and Qwen
with full-text follow-up each surfaced two papers the other missed. Three
high-yield papers received an abstract zero and skipped full-text review.
Those results motivated a second look at keyword hits assigned an
abstract zero. The integrated scheduler remains
opt-in while the follow-up ranking is evaluated.


## Drug–gene candidate replay

Run the comparison from the `ner-revisit-2` worktree. Point it at the
original PMC checkpoint directory. The command reads its SQLite database,
grounded mentions, and cached text. It reports distinct article–drug–gene
pairs and candidate passages on the papers with original positive calls.
Pass `--review-db /path/to/reviews.sqlite` to compare retention of pairs
with at least one curator-approved claim.

```sh
python -m dgilit.pair_replay /path/to/original/checkpoint > pair-comparison.json
python -m dgilit.pair_replay /path/to/original/checkpoint \
  --output /path/to/new/v4-smoke --max-calls 3
```

Omit `--max-calls` for a full fresh replay. Use a new output directory for
each inference run. The fresh replay uses recorded tags and paper text,
the original model and model settings, and the v4 classification contract.
Choose `--strategy sentence`, `adjacent`, or `ranked`. Ranked uses the
adjacent candidate set and orders its tasks using experimental cues.

For new PMC runs, `--pair-strategy` and `--prompt-version v4` opt into the
experimental changes. Export exposes mapping review reasons, candidate cues,
classification rationales, and section-relative offsets for verbatim evidence.
Inspect lost and newly surfaced pairs with the source text before interpreting
changes in baseline pair retention as changes in precision or recall.
