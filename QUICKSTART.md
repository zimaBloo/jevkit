# Quick start: run the Jev grading demo

Needs Python 3.11+ and [uv](https://docs.astral.sh/uv/).

1. **Get the code.**

   ```bash
   git clone https://github.com/zimaBloo/jevkit.git
   cd jevkit
   ```

2. **Install.**

   ```bash
   uv venv && uv pip install -e ".[web]"
   ```

3. **Add the OpenRouter key** (you get it privately; never commit it). Put it in a file
   `k.txt` in this folder; git ignores that file. Check it is found:

   ```bash
   .venv/bin/jevkit key
   ```

4. **Start the app** and open http://127.0.0.1:8765:

   ```bash
   .venv/bin/jevkit serve
   ```

5. **Demo:** click **Grade answers**, then drop
   - slot 1: the golden dataset (`golden_dataset_granlund.csv`),
   - slot 2: the RAG pipeline's report (`elfmo-rag-report-grandlund.csv`),
   - slot 3, optional: the LLM judge's verdicts (`adaptive_rag.verdicts.jsonl`).

   Grading starts by itself and takes a few seconds. The data files are shared separately;
   they are not in git.

Same from the terminal:

```bash
.venv/bin/jevkit grade elfmo-rag-report-grandlund.csv --golden golden_dataset_granlund.csv \
    --judge adaptive_rag.verdicts.jsonl --out graded.xlsx
```
