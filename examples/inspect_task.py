"""Grade an agent's answers with Jev inside an Inspect AI eval.

The "agent" here is Inspect's ``mockllm/model`` returning canned answers (no
LLM cost); in a real eval, swap in your model or agent solver. Only the grading
calls Jev and incurs provider charges. All examples are fictional.

Run with the Inspect CLI::

    inspect eval examples/inspect_task.py

or as a script (prints each score)::

    python examples/inspect_task.py [--log-dir DIR]

Logs go to ``./logs`` unless ``INSPECT_LOG_DIR`` or ``--log-dir`` says otherwise;
view them with ``inspect view``.
"""

from __future__ import annotations

import argparse
from typing import Any

from inspect_ai import Task, eval, task
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessage, ModelOutput, get_model
from inspect_ai.solver import generate

from jevkit.integrations.inspect_ai import jev_scorer

#: Question -> (reference answer, what our pretend agent replies).
CASES = {
    "What support spacing is specified for the fictional Widget F1 frame?": (
        "c/c 420",
        "The studs are spaced 420 mm apart, centre to centre.",
    ),
    "What service life requirement is stated for the B1 test-composite equipment panel?": (
        "18 years",
        "The B1 wall must last 9 years.",
    ),
    "Does fictional instruction K1 require a pre-start sensor check?": (
        "Yes",
        "Yes, instruction K1 requires a pre-start sensor check.",
    ),
}


def canned_agent(messages: list[ChatMessage], *_: Any) -> ModelOutput:
    """The pretend agent: answers each question with its canned reply."""
    question = next(m.text for m in reversed(messages) if m.role == "user")
    _, reply = CASES.get(question, ("", "I don't know."))
    return ModelOutput.from_content(model="mockllm/model", content=reply)


@task
def jev_graded_answers() -> Task:
    """Three fictional product questions; one canned answer is wrong."""
    return Task(
        dataset=[
            Sample(id=i + 1, input=q, target=ref) for i, (q, (ref, _)) in enumerate(CASES.items())
        ],
        solver=generate(),
        scorer=jev_scorer(),
        model=get_model("mockllm/model", custom_outputs=canned_agent),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--log-dir", default=None, help="where Inspect writes its log")
    args = parser.parse_args()
    (log,) = eval(jev_graded_answers(), log_dir=args.log_dir, display="none")
    print(f"status: {log.status}")
    for sample in log.samples or []:
        score = next(iter((sample.scores or {}).values()))
        meta = score.metadata or {}
        print(
            f"sample {sample.id}: {score.value}  certainty={meta.get('certainty')}  "
            f"review={meta.get('needs_review')}  {score.explanation}"
        )
    if log.results:
        for result in log.results.scores:
            metrics = {name: round(m.value, 3) for name, m in result.metrics.items()}
            print(f"{result.name}: {metrics}")


if __name__ == "__main__":
    main()
