"""Grading generated answers against golden answers (no network)."""

from __future__ import annotations

import io
import json
from typing import Any

import pytest
from conftest import FakeJev, yes

from jevkit.grade import (
    COMPLETE_QUESTION,
    TRUTHFUL_QUESTION,
    find_columns,
    grade_table,
    merge_tables,
    read_table,
    write_csv,
    write_xlsx,
)
from jevkit.questions import Question


def jev(truthful: float = 0.95, complete: float = 0.5) -> FakeJev:
    def answer(text: str, question: Question) -> dict[str, Any]:
        if question.text == TRUTHFUL_QUESTION:
            return yes(0.02 if "WRONG" in text else truthful)
        assert question.text == COMPLETE_QUESTION
        return yes(complete)
    return FakeJev(answer=answer, cost=0.0001)


GOLDEN = (b"question,answer\n"
          b'"What is layer 3 of US1?","120 mm thermal insulation"\n'
          b'"What is layer 2 of VS1?","200 mm concrete"\n'
          b'"What is layer 1 of YP2?","bitumen membrane"\n')
OUTPUTS = (b"question,answer,sources\n"
           b'"what is layer 3 of us1","120 mm insulation","R_Y100 p.18"\n'
           b'"What is layer 2 of VS1?","WRONG 300 mm","R_Y100 p.26"\n'
           b'"Some other question?","x",""\n')


def test_merge_matches_by_question_text_and_reports_gaps() -> None:
    table = merge_tables(GOLDEN, "golden.csv", OUTPUTS, "outputs.csv")
    assert [r["generated_answer"] for r in table.rows] == ["120 mm insulation", "WRONG 300 mm", ""]
    assert table.rows[0]["sources"] == "R_Y100 p.18"
    assert table.match["matched_outputs"] == 2 and table.match["outputs_without_golden"] == 1
    assert table.match["golden_without_output"] == 1 and table.match["matched_on"] == "question"


def test_merge_prefers_an_id_column() -> None:
    golden = b"question_id,question,answer\nq1,A?,yes\nq2,B?,no\n"
    outputs = b"question_id,question,answer\nq2,completely different wording,no\n"
    table = merge_tables(golden, "g.csv", outputs, "o.csv")
    assert table.match["matched_on"] == "id"
    assert table.rows[0]["golden_answer"] == "no" and table.rows[0]["generated_answer"] == "no"


def test_merge_needs_question_and_answer_columns() -> None:
    from jevkit.errors import DocumentError

    with pytest.raises(DocumentError, match="question column"):
        merge_tables(b"q,a\n1,2\n", "g.csv", OUTPUTS, "o.csv")


async def test_grade_table_verdicts_and_summary() -> None:
    table = merge_tables(GOLDEN, "golden.csv", OUTPUTS, "outputs.csv")
    seen = []
    graded = await grade_table(table, jev(), on_result=seen.append)
    verdicts = [r.verdict for r in sorted(graded.results, key=lambda r: r.row)]
    assert verdicts == ["pass", "fail", "skipped"]
    assert len(seen) == 3
    s = graded.summary()
    assert (s["pass"], s["fail"], s["skipped"], s["graded"]) == (1, 1, 1, 2)
    assert s["match"]["matched_outputs"] == 2


async def test_single_file_with_labels_reports_agreement() -> None:
    data = (b"question,answer,generated_answer,binary_label\n"
            b"Q1?,a,a,0\nQ2?,b,WRONG,1\nQ3?,c,c,1\n")
    table = read_table(data, "set.csv")
    assert table.mapping["label"] == "binary_label"
    s = (await grade_table(table, jev())).summary()
    assert s["labelled"] == 3 and s["agreement_with_label"] == pytest.approx(2 / 3)


def test_find_columns_explains_what_is_missing() -> None:
    from jevkit.errors import DocumentError

    with pytest.raises(DocumentError, match="generated"):
        find_columns(["question", "answer"])
    found = find_columns(["Question", "Golden Answer", "Model Answer"])
    assert found["golden"] == "Golden Answer" and found["generated"] == "Model Answer"


async def test_outputs_round_trip_to_csv_and_xlsx() -> None:
    from openpyxl import load_workbook

    table = await grade_table(merge_tables(GOLDEN, "g.csv", OUTPUTS, "o.csv"), jev())
    text = write_csv(table).decode()
    assert "jev_p_truthful" in text and "pass" in text
    book = load_workbook(io.BytesIO(write_xlsx(table)))
    assert book.sheetnames == ["graded", "summary"]
    header = [c.value for c in book["graded"][1]]
    assert header[:4] == ["question", "golden_answer", "generated_answer", "sources"]
    xlsx_table = read_table(write_xlsx(table), "graded.xlsx")  # Excel files read back too
    assert len(xlsx_table.rows) == 3


def test_server_streams_rows_then_a_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    from jevkit.server import create_app

    app = create_app()
    fake = jev()

    async def aclose() -> None:
        return None

    fake.aclose = aclose  # type: ignore[attr-defined]
    with TestClient(app) as client:
        app.state.client = fake
        response = client.post("/api/evaluate", data={"stream": "true"},
                               files={"golden": ("golden.csv", GOLDEN, "text/csv"),
                                      "outputs": ("outputs.csv", OUTPUTS, "text/csv")})
        assert response.status_code == 200
        lines = [json.loads(line) for line in response.text.splitlines() if line.strip()]
        assert lines[0]["type"] == "start" and lines[0]["total"] == 3
        rows = [m for m in lines if m["type"] == "row"]
        assert len(rows) == 3 and {r["verdict"] for r in rows} == {"pass", "fail", "skipped"}
        done = lines[-1]
        assert done["type"] == "done" and done["summary"]["graded"] == 2
        download = client.get(f"/api/evaluate/{done['id']}/download?format=csv")
        assert download.status_code == 200 and "jev_verdict" in download.text
        assert client.get("/api/evaluate/nope/download").status_code == 404
        bad = client.post("/api/evaluate", data={"stream": "true"})
        assert bad.status_code == 422


def test_several_answer_columns_are_pipelines_with_cited_sources() -> None:
    chunks = ("[Fixed large RAG | generation attempt 1 (N=64, accepted) | chunk BLD-aa11-p14-1 | "
              "RY003_EN.pdf | page 14 | part 1]\\nXPS 50 mm\\n"
              "[Adaptive RAG | sufficiency check 1 (N=2) | chunk BLD-aa11-p13-1 | RY003_EN.pdf | "
              "page 13 | part 1]\\ntext")
    import csv as _csv
    buffer = io.StringIO()
    writer = _csv.writer(buffer)
    writer.writerow(["question", "large_rag_outcome", "large_rag_answer",
                     "large_rag_total_recorded_cost_usd", "adaptive_rag_outcome",
                     "adaptive_rag_answer", "adaptive_rag_total_recorded_cost_usd", "chunks_used"])
    writer.writerow(["What is layer 3 of US1?", "answer", "120 mm insulation [BLD-aa11-p14-1]",
                     "0.05", "no_evidence", "No answer was generated.", "0.004", chunks])
    table = merge_tables(GOLDEN, "golden.csv", buffer.getvalue().encode(), "report.csv")
    first = [r for r in table.rows if r["question"] == "What is layer 3 of US1?"]
    assert [r["system"] for r in first] == ["large_rag", "adaptive_rag"]
    assert first[0]["sources"] == "RY003_EN.pdf p.14" and first[1]["sources"] == ""
    assert first[0]["outcome"] == "answer" and first[1]["pipeline_cost"] == pytest.approx(0.004)
    assert table.match["systems"] == ["large_rag", "adaptive_rag"]
    assert "system" in table.columns


async def test_summary_per_pipeline() -> None:
    import csv as _csv
    buffer = io.StringIO()
    writer = _csv.writer(buffer)
    writer.writerow(["question", "a_answer", "a_total_recorded_cost_usd", "b_answer",
                     "b_total_recorded_cost_usd"])
    writer.writerow(["What is layer 3 of US1?", "120 mm insulation", "0.5", "WRONG", "0.1"])
    table = merge_tables(GOLDEN, "golden.csv", buffer.getvalue().encode(), "report.csv")
    s = (await grade_table(table, jev(complete=0.9))).summary()
    assert s["by_system"]["a"]["pass"] == 1 and s["by_system"]["b"]["fail"] == 1
    assert s["by_system"]["a"]["pipeline_cost_usd"] == pytest.approx(0.5)


@pytest.mark.parametrize(("truthful", "complete", "verdict"), [
    (0.95, 0.9, "pass"), (0.95, 0.1, "incomplete"), (0.3, 0.1, "fail"), (0.05, 0.9, "fail"),
    (0.7, 0.8, "review"), (0.95, None, "pass"),
])
def test_verdict_rule(truthful: float, complete: float | None, verdict: str) -> None:
    from jevkit.grade import verdict_for

    assert verdict_for(truthful, complete, 0.9) == verdict


def test_large_cells_are_read() -> None:
    big = "x" * 300_000
    data = f'question,answer,generated_answer\nQ?,a,"{big}"\n'.encode()
    assert len(read_table(data, "big.csv").rows[0]["generated_answer"]) == 300_000


def test_a_golden_file_in_the_outputs_slot_is_refused() -> None:
    from jevkit.errors import DocumentError

    golden_like = b"question,answer,generated_answer,binary_label\nWhat is layer 3 of US1?,x,,\n"
    with pytest.raises(DocumentError, match="no model answers"):
        merge_tables(GOLDEN, "golden.csv", golden_like, "golden_dataset_granlund.csv")


def test_other_judge_verdicts_attach_by_id_and_are_summarised() -> None:
    import csv as _csv

    from jevkit.grade import attach_judge_verdicts, read_judge_verdicts

    buffer = io.StringIO()
    writer = _csv.writer(buffer)
    writer.writerow(["comparison_id", "question", "large_rag_answer", "adaptive_rag_answer"])
    writer.writerow(["id-1", "What is layer 3 of US1?", "120 mm insulation", "WRONG 50 mm"])
    table = merge_tables(GOLDEN, "golden.csv", buffer.getvalue().encode(), "report.csv")
    lines = [json.dumps({"id": "id-1", "query": "What is layer 3 of US1?", "verdict": "escalate",
                         "escalation_reasons": ["contradicted_claim"],
                         "runtime": {"claims": [{"claim": "50 mm", "status": "contradicted",
                                                 "rationale": "chunk says 120 mm"}]},
                         "meta": {"judge_model": "x/haiku", "latency_ms": 4000,
                                  "usage": {"cost": 0.001}, "offline_usage": {"cost": 0.0005}}})]
    verdicts = read_judge_verdicts("\n".join(lines).encode(), "adaptive_rag.verdicts.jsonl")
    assert verdicts[0]["pipeline"] == "adaptive_rag"
    assert verdicts[0]["cost"] == pytest.approx(0.0015)
    attach_judge_verdicts(table, verdicts)
    judged = [r for r in table.rows if r.get("judge_verdict")]
    assert len(judged) == 1 and judged[0]["system"] == "adaptive_rag"
    assert judged[0]["judge_reasons"] == "contradicted claim"
    assert "120 mm" in judged[0]["judge_note"]
    assert table.match["judge"]["matched"] == 1


async def test_summary_compares_jev_with_the_other_judge() -> None:
    from jevkit.grade import attach_judge_verdicts

    table = merge_tables(GOLDEN, "golden.csv", OUTPUTS, "outputs.csv")
    attach_judge_verdicts(table, [
        {"id": "", "question": "What is layer 3 of US1?", "pipeline": "answer", "verdict": "pass",
         "reasons": "", "cost": 0.0015, "latency": 4.0, "model": "x/haiku", "note": ""},
        {"id": "", "question": "What is layer 2 of VS1?", "pipeline": "answer",
         "verdict": "escalate", "reasons": "contradicted claim", "cost": 0.0015, "latency": 4.0,
         "model": "x/haiku", "note": ""}])
    o = (await grade_table(table, jev(complete=0.9))).summary()["other_judge"]
    cells = (o["both_accept"], o["both_flag"], o["only_jev_flags"], o["only_other_flags"])
    assert cells == (1, 1, 0, 0)
    assert o["mean_cost_usd"] == pytest.approx(0.0015) and o["model"] == "x/haiku"


def test_run_history_groups_runs_of_the_same_files() -> None:
    """Every finished grading run is listed; the fingerprint picks the runs of the same files."""
    from fastapi.testclient import TestClient

    from jevkit.server import create_app

    app = create_app()
    fake = jev()

    async def aclose() -> None:
        return None

    fake.aclose = aclose  # type: ignore[attr-defined]
    other_outputs = OUTPUTS.replace(b"WRONG 300 mm", b"Wrong 250 mm")
    with TestClient(app) as http:
        app.state.client = fake

        def grade(outputs: bytes) -> dict:
            files = {"golden": ("golden.csv", GOLDEN, "text/csv"),
                     "outputs": ("outputs.csv", outputs, "text/csv")}
            res = http.post("/api/evaluate", files=files)
            assert res.status_code == 200, res.text
            return res.json()

        first, second, other = grade(OUTPUTS), grade(OUTPUTS), grade(other_outputs)
        assert first["fingerprint"] == second["fingerprint"] != other["fingerprint"]
        same = {"fingerprint": first["fingerprint"]}
        runs = http.get("/api/evaluate/runs", params=same).json()["runs"]
        assert [r["id"] for r in runs] == [first["id"], second["id"]]
        assert runs[0]["summary"]["graded"] == 2 and "match" not in runs[0]["summary"]
        assert len(http.get("/api/evaluate/runs").json()["runs"]) == 3
