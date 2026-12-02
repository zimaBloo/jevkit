"""Run a tiny jevkit eval and log it to MLflow (and optionally grade answers in mlflow.genai).

Asks the first few text questions of ``datasets/synthetic_manual_independent.json`` on
their own pages (oracle mode: provider calls are billable), then
logs parameters, metrics and the report JSON as one MLflow run::

    python examples/mlflow_logging.py                     # 3 questions, ./mlflow.db
    python examples/mlflow_logging.py --limit 5 --tracking-uri sqlite:///runs/mlflow.db
    python examples/mlflow_logging.py --genai             # also run mlflow.genai.evaluate

Then browse the runs with ``mlflow ui --backend-store-uri sqlite:///mlflow.db``.
The PDF named in your authorized evaluation set must exist. Public answer examples are synthetic.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from jevkit import Collection, JevClient
from jevkit.evals import EvalReport, EvalSet, load_eval_set, run_eval
from jevkit.integrations.mlflow import jev_mlflow_scorer, log_eval_report

PROJECT = Path(__file__).resolve().parent.parent
DEFAULT_SET = PROJECT / "datasets" / "synthetic_manual_independent.json"

#: Pretend agent answers for the --genai demo: one right, one wrong.
GENAI_ROWS = [
    {
        "inputs": {"question": "What support spacing is specified for equipment panel F1?"},
        "outputs": "The studs are 420 mm apart, centre to centre.",
        "expectations": {"expected_response": "c/c 420"},
    },
    {
        "inputs": {"question": "What service life requirement is stated for the B1 wall?"},
        "outputs": "9 years.",
        "expectations": {"expected_response": "18 years"},
    },
]


async def run_small_eval(set_path: Path, limit: int, run_mode: str) -> EvalReport:
    """The first ``limit`` text-read questions of the set, asked with one shared client."""
    evalset = load_eval_set(set_path)
    if not evalset.pdf or not Path(evalset.pdf).is_file():
        sys.exit(f"The question set refers to {evalset.pdf!r}, which is not on this machine.")
    items = [item for item in evalset.items if item.read == "text"][:limit]
    small = EvalSet(name=f"{evalset.name}[:{len(items)}]", pdf=evalset.pdf, items=items)
    collection = Collection.from_path(evalset.pdf)
    async with JevClient() as jev:
        return await run_eval(small, collection, jev, run_mode=run_mode)


def genai_demo(tracking_uri: str | None, experiment: str) -> None:
    """Grade two pretend agent answers with Jev inside mlflow.genai.evaluate."""
    import mlflow

    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    result = mlflow.genai.evaluate(data=GENAI_ROWS, scorers=[jev_mlflow_scorer()])
    print(f"mlflow.genai.evaluate run {result.run_id}: {result.metrics}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", type=Path, default=DEFAULT_SET, help="question set JSON")
    parser.add_argument("--limit", type=int, default=3, help="questions to ask (default 3)")
    parser.add_argument(
        "--mode",
        choices=["oracle", "system"],
        default="oracle",
        help="oracle: ask on the known page (cheap); system: full pipeline",
    )
    parser.add_argument("--experiment", default="jevkit-examples")
    parser.add_argument(
        "--tracking-uri",
        default=None,
        help="MLflow tracking URI (default: MLflow's, sqlite:///mlflow.db)",
    )
    parser.add_argument(
        "--genai",
        action="store_true",
        help="also grade two answers with jev_mlflow_scorer in mlflow.genai",
    )
    args = parser.parse_args()

    report = asyncio.run(run_small_eval(args.set, args.limit, args.mode))
    metrics = report.metrics()
    for item in report.items:
        mark = "ok " if item.correct else "BAD"
        print(
            f"{mark} {item.id}: expected {item.expect!r}, got {item.got!r} "
            f"(certainty {item.certainty:.2f})" + (f" error: {item.error}" if item.error else "")
        )
    print(
        f"accuracy {metrics['accuracy']:.2f}, wrong but sure {metrics['wrong_but_sure']}, "
        f"cost ${metrics['cost_usd']:.5f}"
    )

    run_id = log_eval_report(report, experiment=args.experiment, tracking_uri=args.tracking_uri)
    print(f"logged MLflow run {run_id} in experiment {args.experiment!r}")
    if args.genai:
        genai_demo(args.tracking_uri, args.experiment)


if __name__ == "__main__":
    main()
