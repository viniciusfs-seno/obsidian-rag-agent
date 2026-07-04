from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from chat_vault import RagAnswer, RagResult
from src.config import AppConfig, IndexProfile, PROJECT_ROOT
from src.evaluation import (
    EvalQuestion,
    EvaluationError,
    evaluate_result,
    load_questions,
    render_eval_report,
    run_evaluation,
)
from src.retrieval import RetrievalResult, RetrievedChunk


def make_config() -> AppConfig:
    return AppConfig(
        vault_path=Path("/vault"),
        db_path=Path("/db"),
        collection_name="collection",
        chat_model="chat",
        embedding_model="embed",
        chunk_size=100,
        chunk_overlap=10,
        top_k=3,
        max_distance=1.2,
        min_relevant_chunks=2,
        default_profile="lore",
        global_ignored_dirs=(),
        profiles={"lore": IndexProfile("lore", (), (), ())},
    )


def make_result(*, answerable=True, llm_calls=1, evidence_count=2) -> RagResult:
    chunks = tuple(
        RetrievedChunk(
            rank=index,
            document="Fato sobre Aurora.",
            path=f"Notas/Aurora {index}.md",
            title=f"Aurora {index}",
            chunk_index=0,
            distance=0.7 + index / 10,
            score=0.5,
            relevant=True,
            threshold_passed=True,
            profile="lore",
            evidence_id=f"E{index}",
            chunk_id=f"id-{index}",
        )
        for index in range(1, evidence_count + 1)
    )
    retrieval = RetrievalResult("l2", chunks, chunks)
    answer = RagAnswer(
        "Aurora aparece explicitamente nas notas.",
        tuple(chunk.evidence_id for chunk in chunks) if answerable else (),
        (),
        answerable=answerable,
    )
    return RagResult(retrieval, answer, False, llm_calls)


class EvaluationTests(unittest.TestCase):
    def test_private_evaluation_patterns_are_ignored_by_policy(self) -> None:
        gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")

        self.assertIn("eval/private_questions.yaml", gitignore)
        self.assertIn("eval/*.private.yaml", gitignore)
        self.assertIn("reports/", gitignore)

    def test_loads_private_question_schema(self) -> None:
        content = """
version: 1
questions:
  - id: aurora
    question: Quem é Aurora?
    expected_behavior: answer
    expected_terms: [Aurora]
    expected_sources: [Aurora]
    forbidden_terms: []
    notes: fixture fictícia
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "questions.yaml"
            path.write_text(content, encoding="utf-8")
            questions = load_questions(path)

        self.assertEqual(len(questions), 1)
        self.assertEqual(questions[0].question_id, "aurora")

    def test_duplicate_ids_are_rejected(self) -> None:
        content = """
version: 1
questions:
  - {id: repetido, question: "A?", expected_behavior: answer}
  - {id: repetido, question: "B?", expected_behavior: no_evidence}
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "questions.yaml"
            path.write_text(content, encoding="utf-8")
            with self.assertRaisesRegex(EvaluationError, "duplicado"):
                load_questions(path)

    def test_pass_warn_and_fail_classification(self) -> None:
        config = make_config()
        passing = EvalQuestion("pass", "Quem?", "answer", ("Aurora",), ("Aurora 1",))
        warning = EvalQuestion("warn", "Quem?", "answer", ("Termo Ausente",))
        failing = EvalQuestion("fail", "Quem?", "no_evidence")

        self.assertEqual(evaluate_result(passing, make_result(), config).status, "PASS")
        self.assertEqual(evaluate_result(warning, make_result(), config).status, "WARN")
        self.assertEqual(evaluate_result(failing, make_result(), config).status, "FAIL")

    def test_safe_refusal_without_llm_passes(self) -> None:
        case = EvalQuestion("negative", "Pergunta externa?", "no_evidence")
        result = make_result(answerable=False, llm_calls=0, evidence_count=0)

        record = evaluate_result(case, result, make_config())

        self.assertEqual(record.status, "PASS")
        self.assertEqual(record.actual_behavior, "no_evidence")

    def test_report_contains_status_and_metrics(self) -> None:
        case = EvalQuestion("aurora", "Quem é Aurora?", "answer", ("Aurora",))
        record = evaluate_result(case, make_result(), make_config())

        report = render_eval_report([record], profile="lore", verify=False)

        self.assertIn("PASS: 1", report)
        self.assertIn("Chunks aceitos: 2", report)
        self.assertIn("Menor distância", report)

    def test_reusable_runner_returns_summary_and_report_path(self) -> None:
        content = """
version: 1
questions:
  - id: aurora
    question: Quem é Aurora?
    expected_behavior: answer
    expected_terms: [Aurora]
"""
        config = make_config()
        session = SimpleNamespace(
            config=config,
            engine=SimpleNamespace(profile_name="lore"),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            questions = root / "private.yaml"
            output = root / "report.md"
            questions.write_text(content, encoding="utf-8")
            summary = run_evaluation(
                profile="lore",
                questions_path=questions,
                output_path=output,
                session=session,
                query=lambda question, verify: make_result(),
            )

            self.assertEqual((summary.pass_count, summary.warn_count, summary.fail_count), (1, 0, 0))
            self.assertEqual(summary.exit_code, 0)
            self.assertEqual(summary.report_path, output.resolve())
            self.assertTrue(output.is_file())


if __name__ == "__main__":
    unittest.main()
