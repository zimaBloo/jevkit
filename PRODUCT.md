# Product

Jevkit is an optional local interface and Python library for TypeSafe Jev decisions over
user-supplied documents and agent outputs. It supports yes/no, choice, scale and locate questions,
page retrieval, evidence previews and review flags based on a configurable confidence threshold.

The local web interface uses FastAPI and static HTML/CSS/JavaScript. The same engine is available
through the CLI, HTTP API and optional Inspect AI/MLflow integrations. The server binds to loopback
by default and is a single-user tool; it does not provide authentication for public hosting.

The primary repository application remains the adaptive versus fixed-context RAG comparison with
golden evaluation and downloadable reports. Jevkit adds a typed page/image experiment, not a
replacement generation pipeline.

All public example names, specifications, contexts, answers and generated test PDFs are synthetic.
Consortium documents, derived answer keys, source screenshots and run reports are private inputs.
No private benchmark measurements are included. Model-reported confidence must be calibrated on
the target corpus before automatic acceptance is used.

Product principles:

1. Show the decision, confidence and source evidence together.
2. Make incomplete coverage and uncertain answers visible.
3. Keep document selection and question controls simple and keyboard accessible.
4. Use the same engine for the local UI and programmatic clients.
5. Report measured requests, tokens and costs, including failed attempts where available.
