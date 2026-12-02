# Jevkit

**Run the grading demo in five steps: [QUICKSTART.md](QUICKSTART.md).**

An optional local Python toolkit for typed document questions and agent-output judging with
[TypeSafe Jev on OpenRouter](https://openrouter.ai/~typesafe/jev-latest).

Jev returns yes/no, multiple-choice, scale and location decisions. Jevkit adds document/page
retrieval, evidence previews, uncertainty flags, a CLI, a Python API and an optional local web UI.
The main repository application compares adaptive versus fixed-context RAG; Jevkit's page-level
benchmark is a separate experiment and does not replace that application or its golden evaluations.

All checked-in examples, reference answers and test contexts are synthetic. Private documents,
question sets, answer keys, screenshots of source documents and generated reports stay outside Git.
No accuracy, cost or latency claim from a private benchmark is published here. Measure these on
your own authorized corpus; model confidence is not a guarantee of correctness.

## Install

Requires Python 3.11+. From this folder:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[web]"
```

Optional extras: `inspect`, `mlflow`, and `dev`. Poppler's `pdftotext` improves PDF layout
extraction (`brew install poppler`); without it the toolkit uses pdfium.

Set `OPENROUTER_API_KEY` (or `JEVKIT_API_KEY`). Alternatively use an ignored `k.txt` or
`.openrouter_key` file, or set `JEVKIT_KEY_FILE`. Keys are re-read for each request and are
sent to OpenRouter only; a custom destination also requires `JEVKIT_ALLOW_CUSTOM_URL=1`.
Never add keys to a document collection.

## Data files

Supply a local file or folder when asking a question. Keep private evaluation sets under the
ignored `datasets/` folder and generated JSON/HTML under the ignored `reports/` folder. There
is no bundled consortium corpus or private answer key. Evaluation JSON names its PDF or uses
`--docs PATH`; see [the format](src/jevkit/evals.py) and [benchmark guide](docs/benchmark.md).
Golden reference answers are evaluation inputs only: do not load them into the document collection.
Tests generate their own fictional training PDF in a temporary directory.

## Use it

### Local web app

```bash
.venv/bin/jevkit serve
```

Opens `http://localhost:8765`. Load authorized local material, choose Yes / No, Choice, Scale or
Locate, and ask. Results show the decision, confidence, evidence, attempts and measured usage.
The default review threshold is 0.9 and can be configured; validate it on your own domain.

### Grading pipeline answers (golden dataset)

In the web app, switch to **Grade answers**. Load the golden dataset (columns `question`,
`answer`) once, then drop the pipeline's outputs (CSV or Excel with `question`, `answer`,
`sources`). Jev pairs each output with its golden answer (by a `question_id` column if both
files have one, else by question text) and grades it live: the probability that the answer is
truthful (nothing contradicts the golden answer) and complete, and a verdict (pass, review,
fail). Download the result as Excel or CSV. One file with `question`, `answer` and
`generated_answer` columns works too. From the command line:

```bash
.venv/bin/jevkit grade pipeline_outputs.csv --golden golden_dataset.xlsx --out graded.xlsx
```

### Command line

Replace the sample paths below with your own files. The questions are fictional examples.

```bash
.venv/bin/jevkit ask /path/to/manual.pdf "Does the example widget require a startup check?"
.venv/bin/jevkit ask /path/to/manual.pdf "Which finish does the example widget use?" \
    --kind choice --options "Blue | Green | White"
.venv/bin/jevkit eval datasets/my-evaluation.json
.venv/bin/jevkit bench datasets/my-evaluation.json --llm openai/gpt-6.2-sol --max-cost 0.50 \
    --html reports/bench.html
.venv/bin/jevkit judge --question "What is 2+2?" --answer "5" --reference "4"
.venv/bin/jevkit key
```

### Python

This self-contained synthetic example needs no document file:

```python
import asyncio
from jevkit import Collection, Engine, JevClient, Question

async def main():
    docs = Collection.from_files([("sample.txt", b"Fictional widget finish: Blue.")])
    async with JevClient() as jev:
        result = await Engine(jev).ask(docs, Question.choice(
            "Which finish does the fictional widget use?", ["Blue", "Green"]))
    print(result.answer.label, result.answer.certainty, result.needs_review)
    print([(e.doc_name, e.page_number) for e in result.evidence])

asyncio.run(main())
```

Judging another agent's answer against a synthetic reference:

```python
import asyncio
from jevkit import JevClient
from jevkit.judge import Judge

async def main():
    async with JevClient() as jev:
        verdict = await Judge(jev).grade_answer(
            "What finish does the fictional widget use?", "blue", reference="Blue")
    print(verdict.verdict, verdict.certainty, verdict.needs_review)

asyncio.run(main())
```

More: [integrations](docs/integrations.md), [HTTP API](docs/http-api.md),
[architecture](docs/architecture.md), [team overview](TEAM_BRIEF.md).

Usage includes provider-reported tokens and charges from successful and failed retry
attempts. A lost response can still have been billed: its unknown charge cannot be
reconstructed and is not included in the reported cost. Spending caps reserve estimates;
actual provider charges may exceed them. Reaching the cap prevents further requests,
including Jev requests; `--max-cost 0` makes no model calls.

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `OPENROUTER_API_KEY` | – | API key (`JEVKIT_API_KEY` works too); else a key file |
| `JEVKIT_KEY_FILE` | – | Path to a key file; else `k.txt` or `.openrouter_key` in the working folder, a parent of it, or next to the project |
| `JEVKIT_MODEL` | `typesafe/jev-1.14-20261014` | Pinned Jev version; `~typesafe/jev-latest` to follow updates |
| `JEVKIT_DECISIONS_URL` | `https://openrouter.ai/api/alpha/decisions` | Jev endpoint. The key is sent there, so a URL outside `https://openrouter.ai` is refused unless `JEVKIT_ALLOW_CUSTOM_URL=1` |
| `JEVKIT_ALLOW_CUSTOM_URL` | – | `1` lets jevkit send the key to a `JEVKIT_DECISIONS_URL` outside OpenRouter (a proxy or test server you trust) |
| `JEVKIT_TIMEOUT` | `60` | Seconds before one request times out |
| `JEVKIT_MAX_RETRIES` | `3` | Retries after rate limits, 5xx answers and network errors |
| `JEVKIT_SURE_THRESHOLD` | `0.9` | Certainty at which answers count as sure |
| `JEVKIT_CONCURRENCY` | `8` | Requests in flight at once |
| `JEVKIT_IMAGE_DPI` | `100` | Resolution of page images sent to Jev |
| `JEVKIT_TEXT_ENGINE` | `auto` | PDF text: `auto`, `poppler` or `pdfium` |
| `JEVKIT_MAX_CANDIDATES` | `24` | Pages with text checked for relevance per question |
| `JEVKIT_MAX_IMAGE_CANDIDATES` | `60` | Pages without a text layer (scans, photos) checked for relevance per question, on top of `JEVKIT_MAX_CANDIDATES` |


An invalid value stops the toolkit with a message naming the configuration variable.

## Development

```bash
.venv/bin/python -m pip install -e ".[web,dev]"
.venv/bin/pytest -q
.venv/bin/ruff check src tests examples
.venv/bin/mypy src/jevkit
```

The default test run uses synthetic fixtures, mocked responses and blocked outbound networking.
`tests/data/judge_cases.json` contains 24 synthetic judge examples. Live tests are separate and
must be explicitly requested with `pytest -m live`; they make billable provider calls.

## Security notes

* `jevkit serve` listens on `127.0.0.1`. Loading folders by path is enabled only on a loopback
  bind; `create_app()` defaults to `allow_local_paths=False`.
* The server is a local single-user tool with shared in-memory collections and a server-side
  key. Keep it local. It has no user authentication or collection isolation for public hosting.
* The server refuses cross-origin `POST` and `DELETE` requests. Host checks while local paths
  are enabled protect against DNS-rebinding. Custom servers on loopback should configure
  `TrustedHostMiddleware` too.
* Keys are not logged or returned. `/api/status` exposes only masked key/account status.
* Uploads stay in memory apart from a temporary copy used by `pdftotext` and framework upload
  spooling; these temporary files are deleted. Declared oversized uploads are refused early.
* HTML reports can contain source evidence and answers. Store and share them with the same
  access restrictions as their source documents. Optional MLflow/Inspect logs can contain
  questions, context and answers; configure those destinations accordingly.
