# Jevkit: team overview

Jevkit adds typed document decisions and answer judging to the ELFMo Decision Lab repository.
The main web application compares adaptive and fixed-context RAG. Jevkit supplies a complementary
local Python toolkit for page/image questions and programmatic judging.

| Capability | Entry point |
|---|---|
| Local document question UI | `jevkit serve` on `127.0.0.1:8765` |
| Typed questions over a file/folder | `jevkit ask`, `Engine.ask` |
| Answer/reference/context judging | `jevkit judge`, `Judge` |
| Evaluation set scoring | `jevkit eval` |
| Jev versus LLM on the same pages | `jevkit bench` |
| Grade a pipeline's answers against a golden dataset (live, per answer: probability truthful and complete, pass / review / incomplete / fail) | web app "Grade answers" mode, `jevkit grade --golden`, `POST /api/evaluate` |
| Evaluation integrations | Inspect AI and MLflow optional extras |

## Public and private material

Checked-in examples and test fixtures are synthetic and are not measurements of consortium
documents. The test suite creates a fictional PDF in a temporary directory. Authorized documents,
derived question sets, golden references, source screenshots and generated reports stay outside Git.
No private benchmark accuracy, cost or latency results are published in this overview.

## Reproducible evaluation

Use your own authorized question set with explicit references and evidence pages. Compare systems
on identical inputs, separate page-oracle and retrieval experiments, include decision/judge costs,
and inspect wrong-but-confident answers. Confidence thresholds are settings, not accuracy guarantees.
Keep golden references separate from retrieval and answer generation. Treat generated reports and
external experiment logs as private when they contain document content.

See [setup](README.md), [architecture](docs/architecture.md), [benchmark methodology](docs/benchmark.md)
and [integrations](docs/integrations.md). The toolkit stays local; the protected production website
continues to use its existing encrypted RAG and golden bundles.
