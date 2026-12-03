import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile

from .io import read_cases
from .runner import METHODS, prepare, trials
from .settings import paper_settings

def parse_args(argv=None):
    defaults = paper_settings()
    parser = argparse.ArgumentParser(prog="ars-crc", description="Select JUnit tests using ARS-CRC or its baselines.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("methods", help="List all selectors")
    run = commands.add_parser("run", help="Select tests for one project/version")
    run.add_argument("--method", choices=METHODS, default="ARS-CRC")
    run.add_argument("--cases", type=Path, required=True, help="UTF-8 CSV with unique test_case IDs")
    run.add_argument("--output", type=Path, required=True, help="Destination JSON for selected test IDs")
    run.add_argument("--budget", type=int, nargs="+", default=defaults.budgets_percent, metavar="PERCENT")
    run.add_argument("--runs", type=int, default=defaults.runs)
    run.add_argument("--seed", type=int, default=defaults.first_seed, help="Seed of the first repetition")
    run.add_argument("--candidate-size", type=int, default=defaults.candidate_size, help="ART candidate set size")
    run.add_argument("--cluster-radius", type=int, default=defaults.cluster_radius, help="ARS-CRC elbow neighborhood")
    run.add_argument("--pairs", type=Path, help="Baseline-specific pair CSV (required for ATM)")
    run.add_argument("--semantic-pairs", type=Path, help="ARS-CRC raw Pearson pair CSV")
    run.add_argument("--structural-pairs", type=Path, help="ARS-CRC raw structural cosine pair CSV")
    run.add_argument("--model-path", help="Local model directory or Hugging Face checkpoint for raw code")
    run.add_argument("--offline", action="store_true", help="Use locally available model files only")
    run.add_argument("--device", help="PyTorch device, e.g. cpu or cuda")
    run.add_argument("--batch-size", type=int, help="Encoding batch size")
    args = parser.parse_args(argv)
    if args.command == "run":
        if not all(0 < b <= 100 for b in args.budget) or len(set(args.budget)) != len(args.budget):
            run.error("Each budget must be a distinct percentage from 1 to 100")
        if args.runs < 1 or not 0 <= args.seed <= 2**32 - args.runs:
            run.error("Expected positive runs and valid uint32 trial seeds")
        if args.candidate_size < 1 or args.cluster_radius < 0 or (args.batch_size is not None and args.batch_size < 1):
            run.error("Invalid candidate set size, cluster radius or batch size")
        inputs = [p for p in (args.cases, args.pairs, args.semantic_pairs, args.structural_pairs) if p]
        if any(p.resolve() == args.output.resolve() for p in inputs):
            run.error("The JSON output must have a different path from every input")
    return args

def save_result(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

def main(argv=None):
    args = parse_args(argv)
    if args.command == "methods":
        print("\n".join(METHODS))
        return
    settings = replace(paper_settings(), candidate_size=args.candidate_size, cluster_radius=args.cluster_radius)
    try:
        rows = read_cases(args.cases)
        select = prepare(args.method, rows, settings, pairs=args.pairs, semantic_pairs=args.semantic_pairs,
                         structural_pairs=args.structural_pairs, model_path=args.model_path, device=args.device,
                         batch_size=args.batch_size, offline=args.offline)
        records = trials(select, [r["test_case"] for r in rows], args.budget, args.runs, args.seed)
        payload = {"method": args.method, "test_case_count": len(rows), "budgets_percent": list(args.budget),
                   "runs_per_budget": args.runs, "first_seed": args.seed, "trials": records}
        if args.method == "ARS-CRC":
            payload.update(candidate_size=settings.candidate_size, cluster_radius=settings.cluster_radius,
                           stage_order=["semantic", "structural"], independent_second_stage_k=True)
        elif args.method.endswith("-ART"):
            payload["candidate_size"] = settings.candidate_size
        save_result(args.output, payload)
    except (ValueError, ImportError, LookupError, OSError) as exc:
        raise SystemExit(f"ars-crc: {exc}") from exc
    print(f"Saved {len(records)} selections to {args.output}")
