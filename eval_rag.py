from __future__ import annotations

import argparse
import sys

from rich.console import Console

from chat_vault import QueryError
from src.config import ConfigError
from src.evaluation import (
    EvaluationError,
    run_evaluation,
)
from src.ollama_runtime import OllamaError


console = Console()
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
    summary = run_evaluation(
        profile=profile,
        verify=verify,
        limit=limit,
        question_id=question_id,
        progress=lambda case_id: console.print(f"[cyan]Caso:[/cyan] {case_id}"),
    )
    console.print(f"Relatório privado: {summary.report_path}")
    console.print(
        f"PASS={summary.pass_count} WARN={summary.warn_count} "
        f"FAIL={summary.fail_count}"
    )
    return summary.exit_code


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
