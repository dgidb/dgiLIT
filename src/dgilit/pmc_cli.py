"""Command-line entry point: python -m dgilit.pmc_cli --help."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .pmc_pipeline import CheckpointConfigurationError, DEFAULT_OUTPUT, PipelineConfig, PMCPipeline
from .ranked_extraction import load_ranked_pmids
from .pmc_store import ResourceLimit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resumable ten-year PMC drug–gene extraction")
    parser.add_argument("command", choices=["discover", "run", "status", "retry-failed", "export"])
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--start", help="Inclusive publication date YYYY-MM-DD (new runs)")
    parser.add_argument("--end", help="Inclusive publication date YYYY-MM-DD (new runs)")
    parser.add_argument("--prompt-version", choices=["v1", "v2", "v3", "v4", "v5"], help="Classifier prompt for a new run")
    parser.add_argument("--pair-strategy", choices=["section", "sentence", "adjacent", "ranked"],
                        help="Candidate strategy for a new run")
    parser.add_argument("--pilot-only", action="store_true", help="Stop after the initial 100-article / 100-inference pilot")
    parser.add_argument("--max-calls", type=int, help="Optional explicit inference cap for the full phase, after pilot")
    parser.add_argument("--detach", action="store_true", help="Run in a detached process with durable run.log (run only)")
    priority = parser.add_mutually_exclusive_group()
    priority.add_argument("--ranked-papers", type=Path, help="Use an experimental ranked PMCID list for run")
    priority.add_argument("--paper-triage", action="store_true",
                          help="Classify retrieved papers before DGI extraction")
    args = parser.parse_args(argv)
    if (args.paper_triage or args.ranked_papers is not None) and (args.command != "run" or args.pilot_only):
        parser.error("--paper-triage and --ranked-papers require a full run")
    try:
        ranked_pmids = load_ranked_pmids(args.ranked_papers) if args.ranked_papers is not None else None
    except (ValueError, OSError) as error:
        parser.error(str(error))
    if args.max_calls is not None and args.max_calls < 0:
        parser.error("--max-calls must be non-negative")
    if bool(args.start) != bool(args.end):
        parser.error("Supply both --start and --end")
    config = PipelineConfig(start=args.start, end=args.end) if args.start else None
    try:
        pipeline = PMCPipeline(args.output, config=config, prompt_version=args.prompt_version,
                               pair_strategy=args.pair_strategy)
    except CheckpointConfigurationError as exc:
        parser.error(str(exc))
    if args.detach:
        if args.command != "run":
            parser.error("--detach applies only to run")
        command = [sys.executable, "-u", "-m", "dgilit.pmc_cli", "run", "--output", str(pipeline.output.resolve())]
        if args.pilot_only:
            command.append("--pilot-only")
        if args.max_calls is not None:
            command.extend(["--max-calls", str(args.max_calls)])
        if args.paper_triage:
            command.append("--paper-triage")
        if args.ranked_papers is not None:
            command.extend(["--ranked-papers", str(args.ranked_papers.resolve())])
        with (pipeline.output / "run.log").open("a") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                       start_new_session=True, cwd=str(pipeline.output.resolve()))
        print(json.dumps({"pid": process.pid, "log": str(pipeline.output / "run.log")}), flush=True)
        return 0
    try:
        if args.command == "discover":
            result = pipeline.discover()
        elif args.command == "run":
            result = pipeline.run(pilot_only=args.pilot_only, max_calls=args.max_calls, ranked_pmids=ranked_pmids,
                                  paper_triage=args.paper_triage)
        elif args.command == "retry-failed":
            result = pipeline.retry_failed()
        elif args.command == "export":
            result = pipeline.export()
        else:
            result = pipeline.status()
        print(json.dumps(result, indent=2), flush=True)
    except (ResourceLimit, KeyboardInterrupt) as exc:
        print(json.dumps({"checkpoint_saved": True, "reason": str(exc)}), flush=True)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
