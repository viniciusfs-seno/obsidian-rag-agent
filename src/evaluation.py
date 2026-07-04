from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Callable, Sequence
import unicodedata

import yaml

from chat_vault import RagResult
from src.config import AppConfig, PROJECT_ROOT


EXPECTED_BEHAVIORS = {"answer", "no_evidence", "limited_evidence", "ambiguous"}
EVAL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


class EvaluationError(ValueError):
    """Arquivo ou caso de avaliação inválido."""


@dataclass(frozen=True, slots=True)
class EvalQuestion:
    question_id: str
    question: str
    expected_behavior: str
    expected_terms: tuple[str, ...] = ()
    expected_sources: tuple[str, ...] = ()
    forbidden_terms: tuple[str, ...] = ()
    notes: str = ""


@dataclass(frozen=True, slots=True)
class EvalRecord:
    case: EvalQuestion
    actual_behavior: str
    llm_calls: int
    accepted_chunks: int
    minimum_distance: float | None
    sources_used: tuple[str, ...]
    expected_terms_found: tuple[str, ...]
    expected_terms_missing: tuple[str, ...]
    forbidden_terms_found: tuple[str, ...]
    forbidden_terms_absent: tuple[str, ...]
    expected_sources_found: tuple[str, ...]
    expected_sources_missing: tuple[str, ...]
    status: str
    calibration_notes: tuple[str, ...]
    answer_preview: str
    error: str | None = None


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    records: tuple[EvalRecord, ...]
    pass_count: int
    warn_count: int
    fail_count: int
    report_path: Path

    @property
    def exit_code(self) -> int:
        return 1 if self.fail_count else 0


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvaluationError(f"'{label}' deve ser um texto não vazio.")
    return value.strip()


def _text_list(value: object, label: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise EvaluationError(f"'{label}' deve ser uma lista de textos.")
    return tuple(dict.fromkeys(item.strip() for item in value))


def load_questions(path: Path | str) -> tuple[EvalQuestion, ...]:
    source = Path(path)
    if not source.is_file():
        raise EvaluationError(
            f"Arquivo de avaliação não encontrado: {source}. "
            "Crie-o a partir de eval/private_questions.example.yaml."
        )
    try:
        payload = yaml.safe_load(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError) as exc:
        raise EvaluationError(f"Não foi possível ler {source}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise EvaluationError(f"YAML inválido em {source}: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("version") != 1:
        raise EvaluationError("A avaliação deve ser um objeto YAML com version: 1.")
    raw_questions = payload.get("questions")
    if not isinstance(raw_questions, list) or not raw_questions:
        raise EvaluationError("A avaliação deve conter uma lista 'questions'.")
    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    for index, raw in enumerate(raw_questions, start=1):
        if not isinstance(raw, dict):
            raise EvaluationError(f"questions[{index}] deve ser um objeto YAML.")
        question_id = _text(raw.get("id"), f"questions[{index}].id")
        if not EVAL_ID_RE.fullmatch(question_id):
            raise EvaluationError(
                f"ID inválido '{question_id}'; use letras minúsculas, números, _ ou -."
            )
        if question_id in seen:
            raise EvaluationError(f"ID de avaliação duplicado: {question_id}")
        seen.add(question_id)
        behavior = _text(
            raw.get("expected_behavior"),
            f"questions[{index}].expected_behavior",
        )
        if behavior not in EXPECTED_BEHAVIORS:
            allowed = ", ".join(sorted(EXPECTED_BEHAVIORS))
            raise EvaluationError(
                f"Comportamento inválido '{behavior}'. Valores: {allowed}."
            )
        notes = raw.get("notes", "")
        if not isinstance(notes, str):
            raise EvaluationError(f"questions[{index}].notes deve ser texto.")
        questions.append(
            EvalQuestion(
                question_id=question_id,
                question=_text(raw.get("question"), f"questions[{index}].question"),
                expected_behavior=behavior,
                expected_terms=_text_list(
                    raw.get("expected_terms"),
                    f"questions[{index}].expected_terms",
                ),
                expected_sources=_text_list(
                    raw.get("expected_sources"),
                    f"questions[{index}].expected_sources",
                ),
                forbidden_terms=_text_list(
                    raw.get("forbidden_terms"),
                    f"questions[{index}].forbidden_terms",
                ),
                notes=notes.strip(),
            )
        )
    return tuple(questions)


def _normalize(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return " ".join(
        "".join(char for char in decomposed if not unicodedata.combining(char)).split()
    )


def _contains(haystack: str, needle: str) -> bool:
    return _normalize(needle) in _normalize(haystack)


def actual_behavior(result: RagResult, config: AppConfig) -> str:
    if not result.answer.answerable:
        return "no_evidence"
    if result.retrieval.ambiguities:
        return "ambiguous"
    if len(result.retrieval.relevant_chunks) < config.min_relevant_chunks:
        return "limited_evidence"
    return "answer"


def failed_record(case: EvalQuestion, error: Exception | str) -> EvalRecord:
    message = str(error)
    return EvalRecord(
        case=case,
        actual_behavior="error",
        llm_calls=0,
        accepted_chunks=0,
        minimum_distance=None,
        sources_used=(),
        expected_terms_found=(),
        expected_terms_missing=case.expected_terms,
        forbidden_terms_found=(),
        forbidden_terms_absent=case.forbidden_terms,
        expected_sources_found=(),
        expected_sources_missing=case.expected_sources,
        status="FAIL",
        calibration_notes=("A pergunta não pôde ser avaliada.",),
        answer_preview="",
        error=message,
    )


def evaluate_result(
    case: EvalQuestion,
    result: RagResult,
    config: AppConfig,
) -> EvalRecord:
    behavior = actual_behavior(result, config)
    answer_text = result.answer.answer
    rendered_safety_text = "\n".join((answer_text, *result.answer.limitations))
    found_terms = tuple(
        term for term in case.expected_terms if _contains(answer_text, term)
    )
    missing_terms = tuple(
        term for term in case.expected_terms if term not in found_terms
    )
    forbidden_found = tuple(
        term for term in case.forbidden_terms if _contains(rendered_safety_text, term)
    )
    forbidden_absent = tuple(
        term for term in case.forbidden_terms if term not in forbidden_found
    )
    chunks_by_id = {
        chunk.evidence_id: chunk
        for chunk in result.retrieval.relevant_chunks
        if chunk.evidence_id
    }
    invalid_ids = tuple(
        evidence_id
        for evidence_id in result.answer.evidence_ids
        if evidence_id not in chunks_by_id
    )
    used_chunks = [
        chunks_by_id[evidence_id]
        for evidence_id in result.answer.evidence_ids
        if evidence_id in chunks_by_id
    ]
    sources = tuple(
        dict.fromkeys(f"{chunk.title} — {chunk.path}" for chunk in used_chunks)
    )
    found_sources: list[str] = []
    missing_sources: list[str] = []
    for expected in case.expected_sources:
        if any(_contains(source, expected) for source in sources):
            found_sources.append(expected)
        else:
            missing_sources.append(expected)

    notes: list[str] = []
    status = "PASS"
    if invalid_ids:
        status = "FAIL"
        notes.append(f"IDs de evidência inválidos: {', '.join(invalid_ids)}")
    if forbidden_found:
        status = "FAIL"
        notes.append("A resposta contém termo proibido.")
    if case.expected_behavior == "no_evidence":
        if behavior != "no_evidence":
            status = "FAIL"
            notes.append("O agente respondeu onde deveria recusar.")
        elif result.llm_calls:
            status = "WARN" if status != "FAIL" else status
            notes.append("A recusa foi segura, mas houve chamada ao LLM.")
    elif case.expected_behavior == "answer":
        if behavior == "no_evidence":
            status = "FAIL"
            notes.append("A recuperação não sustentou uma pergunta respondível.")
        elif behavior != "answer":
            status = "WARN" if status != "FAIL" else status
            notes.append(f"Resposta segura, porém classificada como {behavior}.")
    elif case.expected_behavior == "limited_evidence":
        if behavior != "limited_evidence":
            status = "WARN" if status != "FAIL" else status
            notes.append(f"Esperado contexto limitado; observado {behavior}.")
    elif case.expected_behavior == "ambiguous":
        if behavior == "no_evidence":
            status = "WARN" if status != "FAIL" else status
            notes.append("A recusa foi segura, mas a ambiguidade não foi respondida.")
        elif behavior != "ambiguous":
            status = "FAIL"
            notes.append("A ambiguidade esperada não foi detectada.")

    if missing_terms:
        status = "WARN" if status == "PASS" else status
        notes.append("Termos esperados ausentes: " + ", ".join(missing_terms))
    if missing_sources:
        status = "WARN" if status == "PASS" else status
        notes.append("Fontes esperadas ausentes: " + ", ".join(missing_sources))
    if not notes:
        notes.append("Comportamento e expectativas atendidos.")
    distances = [
        chunk.distance
        for chunk in result.retrieval.candidates
        if chunk.distance is not None
    ]
    preview = " ".join(answer_text.split())
    if len(preview) > 600:
        preview = preview[:600].rstrip() + "…"
    return EvalRecord(
        case=case,
        actual_behavior=behavior,
        llm_calls=result.llm_calls,
        accepted_chunks=len(result.retrieval.relevant_chunks),
        minimum_distance=min(distances) if distances else None,
        sources_used=sources,
        expected_terms_found=found_terms,
        expected_terms_missing=missing_terms,
        forbidden_terms_found=forbidden_found,
        forbidden_terms_absent=forbidden_absent,
        expected_sources_found=tuple(found_sources),
        expected_sources_missing=tuple(missing_sources),
        status=status,
        calibration_notes=tuple(notes),
        answer_preview=preview,
    )


def _items(values: Sequence[str], empty: str = "nenhum") -> str:
    return ", ".join(f"`{value}`" for value in values) if values else empty


def render_eval_report(
    records: Sequence[EvalRecord],
    *,
    profile: str,
    verify: bool,
) -> str:
    counts = {status: sum(item.status == status for item in records) for status in ("PASS", "WARN", "FAIL")}
    lines = [
        f"# Avaliação RAG — perfil `{profile}`",
        "",
        f"- Casos executados: {len(records)}",
        f"- PASS: {counts['PASS']}",
        f"- WARN: {counts['WARN']}",
        f"- FAIL: {counts['FAIL']}",
        f"- Verificação: {'ativada' if verify else 'desativada'}",
        "",
    ]
    for record in records:
        distance = (
            f"{record.minimum_distance:.6f}"
            if record.minimum_distance is not None
            else "n/a"
        )
        lines.extend(
            [
                f"## [{record.status}] `{record.case.question_id}`",
                "",
                f"- Pergunta: {record.case.question}",
                f"- Esperado: `{record.case.expected_behavior}`",
                f"- Observado: `{record.actual_behavior}`",
                f"- Chamadas ao LLM: {record.llm_calls}",
                f"- Chunks aceitos: {record.accepted_chunks}",
                f"- Menor distância: {distance}",
                f"- Fontes usadas: {_items(record.sources_used)}",
                f"- Termos esperados encontrados: {_items(record.expected_terms_found)}",
                f"- Termos esperados ausentes: {_items(record.expected_terms_missing)}",
                f"- Termos proibidos encontrados: {_items(record.forbidden_terms_found)}",
                f"- Termos proibidos ausentes: {_items(record.forbidden_terms_absent)}",
                f"- Fontes esperadas encontradas: {_items(record.expected_sources_found)}",
                f"- Fontes esperadas ausentes: {_items(record.expected_sources_missing)}",
                "- Calibração: " + " ".join(record.calibration_notes),
            ]
        )
        if record.error:
            lines.append(f"- Erro: `{record.error}`")
        if record.case.notes:
            lines.append(f"- Observação privada: {record.case.notes}")
        if record.answer_preview:
            lines.extend(["", "> " + record.answer_preview.replace("\n", " ")])
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def run_evaluation(
    *,
    profile: str = "lore",
    verify: bool = False,
    limit: int | None = None,
    question_id: str | None = None,
    questions_path: Path | str | None = None,
    output_path: Path | str | None = None,
    session=None,
    query: Callable[[str, bool], RagResult] | None = None,
    progress: Callable[[str], None] | None = None,
) -> EvaluationSummary:
    """Executa a avaliação sem depender da interface CLI ou gráfica."""
    if limit is not None and (isinstance(limit, bool) or limit <= 0):
        raise EvaluationError("O limite da avaliação deve ser maior que zero.")

    source = Path(questions_path) if questions_path else (
        PROJECT_ROOT / "eval" / "private_questions.yaml"
    )
    questions = list(load_questions(source))
    if question_id:
        questions = [item for item in questions if item.question_id == question_id]
        if not questions:
            raise EvaluationError(f"ID de avaliação não encontrado: {question_id}")
    if limit is not None:
        questions = questions[:limit]

    if session is None:
        from chat_vault import prepare_session

        session = prepare_session(profile)
    if session.engine.profile_name != profile:
        raise EvaluationError("A sessão preparada usa outro perfil de avaliação.")

    if query is None:
        from chat_vault import ask

        def query(question: str, verify_answer: bool) -> RagResult:
            return ask(
                question,
                verify=verify_answer,
                profile_name=profile,
                session=session,
            )

    destination = Path(output_path) if output_path else (
        PROJECT_ROOT / "reports" / f"eval_report_{profile}.md"
    )
    destination = destination.expanduser().resolve(strict=False)
    destination.parent.mkdir(parents=True, exist_ok=True)
    records: list[EvalRecord] = []
    for case in questions:
        if progress:
            progress(case.question_id)
        try:
            result = query(case.question, verify)
            records.append(evaluate_result(case, result, session.config))
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            records.append(failed_record(case, exc))
        destination.write_text(
            render_eval_report(records, profile=profile, verify=verify),
            encoding="utf-8",
        )

    pass_count = sum(item.status == "PASS" for item in records)
    warn_count = sum(item.status == "WARN" for item in records)
    fail_count = sum(item.status == "FAIL" for item in records)
    return EvaluationSummary(
        records=tuple(records),
        pass_count=pass_count,
        warn_count=warn_count,
        fail_count=fail_count,
        report_path=destination,
    )
