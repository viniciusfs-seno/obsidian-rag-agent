from __future__ import annotations

import argparse
from pathlib import Path
import sys

from rich.console import Console
from rich.progress import track

from chat_vault import QueryError, ask, prepare_session
from src.config import ConfigError, PROJECT_ROOT
from src.evaluation import (
    EvaluationError,
    evaluate_result,
    failed_record,
    load_questions,
    render_eval_report,
)
from src.ollama_runtime import OllamaError


console = Console()
DEFAULT_QUESTIONS = PROJECT_ROOT / "eval" / "private_questions.yaml"


def positive_integer(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("deve ser um número inteiro") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("deve ser maior que zero")
    return result


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Executa a suíte privada de avaliação do RAG local."
    )
    parser.add_argument("--profile", default="lore", help="perfil de consulta")
    parser.add_argument("--verify", action="store_true", help="verifica cada resposta")
    parser.add_argument("--limit", type=positive_integer, help="limita a quantidade de casos")
    parser.add_argument("--id", dest="question_id", help="executa somente um ID")
    return parser


def run(
    *,
    profile: str,
    verify: bool,
    limit: int | None,
    question_id: str | None,
) -> int:
    questions = list(load_questions(DEFAULT_QUESTIONS))
    if question_id:
        questions = [item for item in questions if item.question_id == question_id]
        if not questions:
            raise EvaluationError(f"ID de avaliação não encontrado: {question_id}")
    if limit is not None:
        questions = questions[:limit]
    session = prepare_session(profile)
    records = []
    output = PROJECT_ROOT / "reports" / f"eval_report_{profile}.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    for case in track(questions, description="Avaliando perguntas..."):
        console.print(f"[cyan]Caso:[/cyan] {case.question_id}")
        try:
            result = ask(
                case.question,
                verify=verify,
                profile_name=profile,
                session=session,
            )
            records.append(evaluate_result(case, result, session.config))
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            records.append(failed_record(case, exc))
        output.write_text(
            render_eval_report(records, profile=profile, verify=verify),
            encoding="utf-8",
        )
    pass_count = sum(item.status == "PASS" for item in records)
    warn_count = sum(item.status == "WARN" for item in records)
    fail_count = sum(item.status == "FAIL" for item in records)
    console.print(f"Relatório privado: {output}")
    console.print(f"PASS={pass_count} WARN={warn_count} FAIL={fail_count}")
    return 1 if fail_count else 0


def main(argv: list[str] | None = None) -> int:
    parser = create_parser()
    try:
        arguments = parser.parse_args(sys.argv[1:] if argv is None else argv)
    except SystemExit as exc:
        return int(exc.code)
    try:
        return run(
            profile=arguments.profile,
            verify=arguments.verify,
            limit=arguments.limit,
            question_id=arguments.question_id,
        )
    except KeyboardInterrupt:
        console.print("\n[yellow]Avaliação interrompida.[/yellow]")
        return 130
    except (ConfigError, EvaluationError, OllamaError, QueryError) as exc:
        console.print(f"[red]Erro:[/red] {exc}")
        return 2
    except Exception as exc:
        console.print(f"[red]Erro inesperado durante a avaliação:[/red] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
