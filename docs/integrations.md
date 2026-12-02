# Judging agents, Inspect AI and MLflow

Use Jev as a configurable first-line judge of another agent's answers, claims or tool calls.
Confidence is model-reported and needs validation on your own corpus. The public examples and
24 judge cases in `tests/data/judge_cases.json` are entirely synthetic; no private benchmark
accuracy, latency or cost result is claimed here. Real requests are billable.

## The Judge

The examples below run inside an `async def` (or a notebook, which allows top-level `await`).

```python
from jevkit import JevClient
from jevkit.judge import Judge

async with JevClient() as jev:
    judge = Judge(jev)

    # 1. Grade an answer against a reference (strict: wrong units or partial answers fail)
    v = await judge.grade_answer("What support spacing does F1 use?",
                                 answer="420 mm centre to centre", reference="c/c 420")
    print(v.verdict, v.p_pass, v.certainty, v.needs_review, v.reason)
    # pass 0.95 0.95 False "Jev is 95% sure the answer matches the reference."

    # 2. Grade against source material instead (one text or a list of passages)
    v = await judge.grade_answer("Is F1 load-bearing?", "Yes, it carries loads.",
                                 context=["Test-frame wall, non-load-bearing ..."])

    # 3. Check a claim: supported / contradicted / not found
    v = await judge.check_claim("The F4 wall is rated Test40.", context=page_text)
    print(v.details["label"])          # "supported", "contradicted" or "not_found"

    # ... or let Jev find the evidence pages in a folder itself
    from jevkit import Collection, Engine
    docs = Collection.from_files([("sample.txt", b"Fictional cover T1 needs Test30.")])
    v = await Judge(jev, Engine(jev)).check_claim("The T1 roof needs Test30.", collection=docs)

    # 4. A rubric: one yes/no per criterion, batched into one request
    r = await judge.rubric(agent_output, {
        "cites_page": "Names the drawing page the value comes from",
        "has_units": "Gives every number with its unit",
    }, task="Report the fire class of F4")
    print(r.score, r.passed, r.needs_review, {k: c.verdict for k, c in r.criteria.items()})

    # 5. A tool call (the agent-eval harness case: choice, arguments, outcome)
    r = await judge.check_tool_call(
        task="Set the inlet pressure to 120 kPa",
        tool_name="set_boundary_condition",
        arguments='{"name": "inlet", "pressure": 120}',     # dict or JSON string
        available_tools=["set_boundary_condition", "run_solver", "read_result"],
        tool_result="inlet pressure = 120 Pa",
        expected_state="inlet pressure = 120 kPa")
    # criteria: tool_choice, arguments (complete, with units), outcome
```

`Verdict` fields: `verdict` (`pass` / `fail` / `unsure`), `p_pass`, `certainty`,
`needs_review` (certainty below `Settings.sure_threshold`), `reason` (one plain sentence),
`details`, `usage`. `RubricResult`: `criteria` (name → `Verdict`), `score` (share passed),
`passed`, `needs_review`, `usage`.

Synchronous helpers for scripts: `grade_answer_sync`, `check_claim_sync`, `rubric_sync` in
`jevkit.judge` (each creates its own client; do not call them inside a running event loop).

### The escalation rule

```python
results = [await judge.grade_answer(q, a, reference=ref) for q, a, ref in batch]
auto = [r for r in results if not r.needs_review]     # trust these
review = [r for r in results if r.needs_review]       # send to a person / larger model
```

This is the "small model first, escalate when unsure" ladder from the ELFMo topics: Jev
handles the clear cases for fractions of a cent, and people only look at the rest.

## Inspect AI

Install the extra: `uv pip install -e ".[inspect]"`.

```python
from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.solver import generate
from jevkit.integrations.inspect_ai import jev_scorer

@task
def drawings_qa():
    return Task(
        dataset=[Sample(input="What finish does the fictional widget use?",
                        target="Blue")],
        solver=generate(),                     # your agent or model
        scorer=jev_scorer(),                   # Jev grades output vs target
    )
```

* `jev_scorer(mode="reference")` grades `state.output.completion` against the target; with
  several targets each is tried and the best counts.
* `jev_scorer(mode="rubric", criteria={...})` checks the output against criteria instead
  (per-sample criteria can also come from `sample.metadata["criteria"]`).
* Scores are `CORRECT`/`INCORRECT` with `metadata` holding `p_pass`, `certainty`,
  `needs_review` and `verdict`, so you can filter unsure samples in `inspect view`.
* Metrics: accuracy and stderr. The API key never appears in Inspect logs.

A runnable example with Inspect's mock model as the agent (no LLM cost; only the grading
calls Jev and incurs provider charges): `examples/inspect_task.py` (`inspect eval examples/inspect_task.py`).

## MLflow

Install the extra: `uv pip install -e ".[mlflow]"`.

**Log eval runs** (question sets run with `jevkit eval` or `jevkit.evals.run_eval`):

```bash
jevkit eval datasets/my-evaluation.json --mlflow   # the set names its PDF; --docs is optional
mlflow ui     # then open http://127.0.0.1:5000
```

```python
from jevkit.integrations.mlflow import log_eval_report
run_id = log_eval_report(report, experiment="jevkit", run_name="independent-system")
```

Each run gets the parameters (model, run mode, set, question count), every numeric metric
(accuracy, accuracy when sure, wrong-but-sure count, page hit rate, cost, median time, and
`accuracy.<level>` per question level) and the full report JSON as an artifact. Tracking goes
where `MLFLOW_TRACKING_URI` points, else MLflow's default (`sqlite:///mlflow.db` in the
working directory).

**Use Jev as an MLflow GenAI scorer:**

```python
import mlflow
from jevkit.integrations.mlflow import jev_mlflow_scorer

mlflow.genai.evaluate(
    data=[{"inputs": {"question": "Is F1 load-bearing?"},
           "outputs": "No, it is a non-load-bearing test-frame wall.",
           "expectations": {"expected_response": "No"}}],
    scorers=[jev_mlflow_scorer()],
)
```

It returns a `Feedback` per row (`value` True when Jev judges the answer correct, the reason
as rationale, certainty and review flag in metadata). Rows it cannot grade get an error
`Feedback` instead of stopping the evaluation.

Example: `examples/mlflow_logging.py`.

## From other languages or services

Run `jevkit serve` and call the HTTP API (`docs/http-api.md`):

```bash
curl -s localhost:8765/api/judge -H 'content-type: application/json' \
  -d '{"question": "What is 2+2?", "answer": "5", "reference": "4"}'
```

Or the CLI: `jevkit judge --question "What is 2+2?" --answer 5 --reference 4 --json`.
