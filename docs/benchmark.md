# Benchmark: Jev versus LLMs, and Jev as a judge

`jevkit bench` asks Jev and one or more LLMs the same questions about the same pages and
compares them on accuracy, calibration, cost and speed. In the same run it measures Jev as a
grader of other models' answers, without an answer key. Code: `src/jevkit/bench.py` (run and
metrics) and `src/jevkit/bench_report.py` (HTML page).

```bash
# Jev alone (and the judge test) on every question set
.venv/bin/jevkit bench datasets/my-evaluation.json

# Against two frontier models, with a spending cap, saving JSON and HTML
.venv/bin/jevkit bench datasets/my-evaluation.json \
    --llm openai/gpt-6.2-sol --llm anthropic/claude-opus-5.5 --max-cost 0.50 \
    --out reports/bench.json --html reports/bench.html

# After topping up the key: continue the same run on more pages
.venv/bin/jevkit bench datasets/my-evaluation.json \
    --llm openai/gpt-6.2-sol --llm anthropic/claude-opus-5.5 --max-cost 2.00 \
    --resume reports/bench.json --out reports/bench.json --html reports/bench.html

# Statistics: three cheap models, each answering every question three times
.venv/bin/jevkit bench datasets/my-evaluation.json \
    --llm qwen/qwen3.7-flash --llm openai/gpt-6-luna --llm anthropic/claude-haiku-5.5 \
    --repeat 3 --max-cost 1.40 --out reports/bench_judge.json --html reports/bench_judge.html
```

`--repeat N` asks every LLM N times per page; the runs are separate systems (`model`,
`model#2`, …), so the report shows the spread of accuracy between runs, how often a model gave
the same answer every time, and how consistent Jev's verdicts are on the same answer text.

## What a run does

For every page that has questions:

1. **Same material, same options.** Jev and each LLM get the page's text layer and a
   1568-pixel image of it (what Jev reads in `auto` mode), the question and its options.
   Choice options are shown to the LLM as letters A, B, C… in the order Jev gets them,
   including Jev's "Not stated in the material" option when a question allows it. Each
   system answers all of a page's questions in one request, so cost and time are per
   request, shared out over its questions.
2. **LLM answers** come back as JSON (`{"answers": [{"id", "answer", "confidence"}]}`,
   with a JSON schema response format when the model supports it). Letters map to options;
   yes/no words to Yes/No; locate answers are four numbers (fractions, percentages or
   pixels of the page image). Confidence is the model's own stated probability.
3. **Judge test.** Jev sees the page and, per question, one proposed answer at a time
   (`JUDGE_QUESTION` in `bench.py`): the correct answer, one wrong option (or the opposite
   yes/no) and every LLM answer. It never sees the key. Identical answer texts share one
   Jev question.
4. **Scoring.** Choice and yes/no answers are right when they equal the key; locate boxes
   when they overlap the position of the key words in the PDF's text layer (and cover less
   than a quarter of the page). "Sure" means confidence ≥ 0.9 for every system.

LLMs answer the first `--llm-pages` pages of a shuffled order that takes one page from each
question set in turn (`--seed`), so every LLM sees the same pages and every set is
represented. Without `--llm-pages` they continue until the spending cap is near.

## The spending cap

`--max-cost` (default $0.50, and never more than the credit left on the key) covers the whole
run, Jev included. Before each LLM page the cost of all its LLM requests is reserved from an
estimate: the model's price list at first, then a fit of what the model's pages really cost
(a part per page plus a part per question), with a margin. Jev requests also consume the shared budget. Its reserved allowance must fit inside the remaining
budget; when requests no longer fit, the run stops with unprocessed items left for a later run. If a page does not fit while other LLM requests are running, it waits for them
to finish; if it still does not fit, LLM questions stop there and further requests stop when the shared budget is exhausted (the report says where). The estimate is not a hard upper bound: a page
can cost more than estimated, so a run can end slightly above the cap.

LLM requests are retried only when they did no work (no connection, 429, 502, 503). A request
that may have run without an answer coming back (read timeout, 500, 504, 52x) is not repeated
and is counted at its estimated cost. A rejected key or an empty balance stops the whole run;
the pages not asked are left for `--resume`.
`--resume` reuses answers only when source content, questions and model/settings fingerprints
match. Changed inputs invalidate cached answers; legacy reports without fingerprints are rerun.
Usage includes earlier billed attempts, including failed attempts.

## Reading the report

* **Every system**: accuracy, accuracy when sure, wrong-but-sure count, ECE (the average gap
  between stated confidence and accuracy, 0 is perfect), cost per question and the median
  request time. Jev answers every question and LLMs only their pages, so compare the two
  in the head-to-head section.
* **Head to head**: Jev and one LLM on exactly the questions both answered, with an outcome
  split (both right, only one right, both wrong), cost ratio, speed ratio, and accuracy per
  question level.
* **Jev as a judge**: for the correct answers, the wrong answers and the LLMs' answers:
  forced-choice accuracy, the share Jev was sure about, how many wrong answers it failed or
  sent to review ("flagged"), how many wrong answers it passed while sure (the costly
  mistake for a first-line grader), and how many right answers it failed while sure.
* **Sure verdicts that contradict the key**: every time Jev passed a wrong answer or failed a
  right one while sure. Each is either a judging mistake or a wrong key entry.
* **Stability**: with `--repeat`, accuracy per run and its standard deviation, and how often a
  model gave the same answer in every run; how often Jev's pass/fail agrees when it grades the
  same answer text in separate requests. Accuracies carry 95% Wilson intervals ("±").
* **Answer-key entries to re-check**: questions where at least two systems agree with each
  other against the key (locate questions are left out: two wrong boxes are not one answer).
  These are the first place to look for a wrong key.

## Question sets

Supply your own authorized evaluation JSON using the grouped format in `src/jevkit/evals.py`.
Each item names a question, options if applicable, expected answer and source page. Locate
questions use `expect_word`; `why` can hold private evidence but is ignored by the loader.
Keep these files under ignored `datasets/` and reports under ignored `reports/`.

All checked-in examples and automated test inputs are synthetic. There is no published
consortium question set, source screenshot or measured private benchmark result. Generate a
fresh report on your own data rather than treating example responses as evidence of accuracy.

This page-level experiment differs from the main application's adaptive-versus-fixed-context
RAG comparison. Page-oracle accuracy does not measure document retrieval or generated prose.
