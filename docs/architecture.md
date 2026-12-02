# Architecture

jevkit is a small Python package with one job: turn questions about documents (or about
another agent's output) into requests for TypeSafe Jev, and turn Jev's typed answers into
something a person or a program can act on. Everything else (CLI, web app, Inspect AI, MLflow)
is a thin client of the same core.

```
                    ┌────────────────────────── clients ──────────────────────────┐
                    │  web app (server/)   CLI (cli.py)   Inspect AI   MLflow      │
                    └──────────┬───────────────┬──────────────┬───────────┬───────┘
                               │               │              │           │
                         ┌─────▼─────┐   ┌─────▼─────┐   ┌────▼────┐ ┌────▼────┐
                         │  engine   │   │   evals   │   │  judge  │ │ (your   │
                         │ ask(...)  │   │ run_eval  │   │ grade / │ │  code)  │
                         └──┬─────┬──┘   └─────┬─────┘   │ rubric  │ └────┬────┘
                            │     │            │         └────┬────┘      │
              ┌─────────────▼┐  ┌─▼────────────▼──────────────▼───────────▼──┐
              │ collection + │  │ client: JevClient (retries, concurrency,    │
              │ documents +  │  │ usage, key re-read per request)             │
              │ retrieval    │  └──────────────────────┬──────────────────────┘
              └──────────────┘                         │ HTTPS
                                          OpenRouter /api/alpha/decisions (Jev)
```

## Modules

| Module | Responsibility | Depends on |
|---|---|---|
| `config` | `Settings` (env overrides), API key lookup (env, `k.txt` / `.openrouter_key`, re-read every request) | – |
| `errors` | One exception family with user-readable messages and HTTP status codes | – |
| `questions` | `Question` (yesno, choice, scale, locate), `Answer`, wire format, answer parsing | pydantic |
| `client` | `JevClient`: async HTTP, retries with backoff, concurrency limit, usage/cost accounting, `key_info` | httpx |
| `documents` | Load PDF/image/text files into `Page`s; layout-preserving text; page rendering | pypdfium2, Pillow, optional poppler |
| `collection` | A loaded set of documents, keyword index, image cache; registry for the server | documents, retrieval |
| `retrieval` | BM25 keywords, identifier matching, Jev relevance, combined ranking | client (types only) |
| `engine` | `Engine.ask`: scope decision, page finding, reading mode, follow-up attempts, result | all of the above |
| `evals` | Question-set formats, scoring (incl. locate boxes), system/oracle runs, metrics | engine |
| `judge` | Grade another agent's answer, check claims, rubrics, tool-call checks | client, engine |
| `bench` | Jev vs LLMs on the same pages and options; Jev grading the LLMs without the key; spending cap; metrics (accuracy, calibration, cost, speed) | evals, client, httpx |
| `bench_report` | Self-contained HTML page for a benchmark report | bench |
| `integrations` | Inspect AI scorer, MLflow logging/scorer (optional extras, imported lazily) | judge, evals |
| `server` | FastAPI JSON API + the single-page UI (optional extra `web`); path loading opt-in, Origin and Host checks | engine |
| `cli` | `jevkit ask / eval / bench / judge / serve / key` | everything |

The core (`config` … `engine`) has four runtime dependencies (httpx, pydantic, pypdfium2,
Pillow) and no web framework, so it can be embedded anywhere.

## How a question is answered

`Engine.ask(collection, question, AskOptions(mode, scope, page_ids))`:

1. **Scope.** With `scope="auto"`, Jev itself is asked (on the question text alone) whether
   the question is about the collection as a whole: counting, listing, ranking or comparing
   across pages. If yes and the collection's text fits (`max_whole_chars`, default 150k
   characters), all page texts go into one request. Otherwise the best page(s) are used.
2. **Candidates.** Pages are ranked by BM25 keywords and by *identifier match*: tokens that mix
   letters and digits (`K3`, `B1`, `IE2000`) and appear on few pages. Up to
   `max_candidates` pages with text, plus up to `max_image_candidates` pages without a text
   layer (keywords cannot rank those), become candidates; a note says when some were skipped.
3. **Relevance.** Each candidate is checked by Jev in parallel ("does this page contain the
   information needed …?"). Image-only pages are checked from a low-resolution render.
4. **Ranking.** Reciprocal rank of relevance + reciprocal rank of keywords + identifier match.
5. **Answer.** The top page is read as text + image (`mode="auto"`), text only or image only.
   If the answer is unsure or "not stated", the next page is tried (up to `max_attempts`,
   skipping pages with low relevance and no identifier match). The clearest answer wins.
6. **Result.** `AskResult` carries the answer, the evidence pages, every attempt and the
   ranked candidates, notes, total usage (requests, tokens, USD) and wall time, and
   `needs_review` when the answer is below the sure threshold.

## Evaluation and limits

The public examples are synthetic. Evaluate retrieval, typed answers and review thresholds on
separate authorized sets before relying on them. A high confidence score can still be wrong.
Page/image limits can leave material unread; callers must retain coverage notes and review flags.
Use oracle-page runs to isolate model decisions and full-system runs to measure retrieval too.
Keep answer keys outside document collections and generation inputs.

Text plus images can expose layout facts absent from the text layer. Identifier matching can
help retrieve exact items. Neither choice guarantees full coverage: inspect evidence pages and
include missing-information questions in the evaluation. The model version is pinned by default;
record provider/model/settings and corpus revision with each result.

## Jev API notes (learned by probing; not officially documented here)

* Endpoint `POST https://openrouter.ai/api/alpha/decisions`, body
  `{"model", "state", "questions"}`; `questions` is an object keyed by name.
* Question types: `noul` (needs `instructions`), `choice` (`criteria`: object key→description),
  `score` (`criteria`: list of levels), `box` (`instructions`).
* `state` may be a string, a JSON object, or a list mixing `{"type":"text"}` and
  `{"type":"image_url"}` parts.
* Batch size and concurrency are configurable; validate provider limits for your deployment.
* Jev reads images as pixels (a blank page and a full drawing of the same size cost the same
  tokens); it cannot transcribe text, only judge it.

## Extending

* **New question type or prompt:** `questions.py` (`Question.to_payload`, `parse_answer`).
* **New file type:** `documents.py` (`load_bytes`), returning `Page`s with text and
  `kind` (`pdf` / `image` / `text`); `render_page` if it has a picture.
* **Different retrieval:** replace `Engine._candidates`; it returns ranked `Candidate`s.
* **Another client:** use `Engine` / `Judge` directly, or call the HTTP API (`docs/http-api.md`).
