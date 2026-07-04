from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
import re
from typing import Any, Sequence
from urllib.parse import quote, urlencode

import gradio as gr

from chat_vault import RagResult, render_response
from src.config import AppConfig, ConfigError, DEFAULT_CONFIG_PATH, PROJECT_ROOT, load_config
from src.evaluation import EvaluationSummary
from src.ollama_runtime import OllamaError
from src.rag_service import RagQueryOptions, RagService
from src.retrieval import format_distance


LOCAL_UI_HOSTS = {"127.0.0.1", "localhost", "::1"}
RAG_CONCURRENCY_ID = "local-rag-operations"
SOURCE_HEADERS = [
    "Título",
    "Path",
    "Chunk",
    "Distância",
    "Origem",
    "Papel",
    "Citação",
    "Obsidian",
]


def safe_obsidian_uri(vault_name: str, relative_path: str) -> str | None:
    """Cria URI somente para um path POSIX relativo que não escapa do vault."""
    if not vault_name.strip() or not isinstance(relative_path, str):
        return None
    if (
        not relative_path.strip()
        or "\\" in relative_path
        or relative_path.startswith(("/", "~"))
        or re.match(r"^[A-Za-z]:", relative_path)
    ):
        return None
    path = PurePosixPath(relative_path)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in path.parts):
        return None
    query = urlencode(
        {"vault": vault_name.strip(), "file": path.as_posix()},
        quote_via=quote,
        safe="",
    )
    return f"obsidian://open?{query}"


def evidence_state(result: RagResult, config: AppConfig) -> str:
    if not result.answer.answerable or not result.retrieval.relevant_chunks:
        return "insuficiente"
    if len(result.retrieval.relevant_chunks) < config.min_relevant_chunks:
        return "limitada"
    return "suficiente"


def source_rows(result: RagResult, config: AppConfig) -> list[list[Any]]:
    rows: list[list[Any]] = []
    cited = set(result.answer.evidence_ids)
    vault_name = config.obsidian_vault_name or config.vault_path.name
    chunks = (*result.retrieval.relevant_chunks, *result.retrieval.auxiliary_chunks)
    for chunk in chunks:
        role = "auxiliar" if chunk.auxiliary_kind else "evidência principal"
        citation = (
            "citada"
            if chunk.evidence_id in cited
            else ("citável" if chunk.evidence_id else "não citável")
        )
        uri = safe_obsidian_uri(vault_name, chunk.path)
        rows.append(
            [
                chunk.title,
                chunk.path,
                chunk.chunk_index,
                format_distance(chunk.distance),
                chunk.source_label,
                role,
                citation,
                f"[Abrir]({uri})" if uri else "—",
            ]
        )
    return rows


def _compact_preview(text: str, limit: int = 300) -> str:
    compact = " ".join(text.split()).replace("|", "\\|")
    return compact if len(compact) <= limit else compact[:limit].rstrip() + "…"


def render_debug(result: RagResult, config: AppConfig) -> str:
    retrieval = result.retrieval
    lines = [
        "### Diagnóstico da recuperação",
        "",
        f"- Subconsultas: {' · '.join(retrieval.subqueries) or 'nenhuma'}",
        f"- Candidatos: {len(retrieval.candidates)}",
        f"- Evidências aceitas: {len(retrieval.relevant_chunks)}",
        f"- Auxiliares: {len(retrieval.auxiliary_chunks)}",
        f"- Limiar L2: {config.max_distance:.4f}",
        f"- Consultas estruturadas: {' · '.join(retrieval.structured_queries) or 'nenhuma'}",
        f"- Rejeições históricas: {len(retrieval.structured_rejections)}",
        f"- Expansões por wikilink: {' · '.join(retrieval.expansions) or 'nenhuma'}",
    ]
    if retrieval.ambiguities:
        lines.append(
            "- Ambiguidades: "
            + " · ".join(
                f"{item.term} → {', '.join(item.paths)}"
                for item in retrieval.ambiguities
            )
        )
    else:
        lines.append("- Ambiguidades: nenhuma")

    lines.extend(
        [
            "",
            "#### Candidatos principais",
            "",
            "| # | Estado | Distância | Score | Origem | Boosts | Nota/chunk | Prévia |",
            "| ---: | --- | ---: | ---: | --- | --- | --- | --- |",
        ]
    )
    for index, chunk in enumerate(retrieval.candidates, start=1):
        state = (
            "aceito"
            if chunk.relevant
            else ("limiar OK, não selecionado" if chunk.threshold_passed else "rejeitado")
        )
        lines.append(
            f"| {index} | {state} | {format_distance(chunk.distance)} | {chunk.score:.6f} | "
            f"{chunk.source_label} | {', '.join(chunk.boost_reasons) or '—'} | "
            f"`{chunk.path}` #{chunk.chunk_index} | {_compact_preview(chunk.document)} |"
        )
        if chunk.structured_reason:
            promotion = f"; promovido de {chunk.promoted_from}" if chunk.promoted_from else ""
            lines.append(
                f"  - **structured_exact:** `{chunk.structured_reason}`{promotion} — "
                f"{_compact_preview(chunk.structured_excerpt or '')}"
            )

    lines.extend(
        [
            "",
            "#### Contexto auxiliar",
            "",
            "| Tipo | Incluído | Distância | Origem | Nota/chunk | Prévia |",
            "| --- | --- | ---: | --- | --- | --- |",
        ]
    )
    if not retrieval.auxiliary_chunks:
        lines.append("| — | — | — | — | Nenhum | — |")
    for chunk in retrieval.auxiliary_chunks:
        lines.append(
            f"| {chunk.auxiliary_kind or 'auxiliar'} | "
            f"{'sim' if chunk.context_included else 'não (orçamento)'} | "
            f"{format_distance(chunk.distance)} | {chunk.source_label} | "
            f"`{chunk.path}` #{chunk.chunk_index} | {_compact_preview(chunk.document)} |"
        )
    if retrieval.structured_rejections:
        lines.extend(["", "#### Rejeições históricas", ""])
        for rejection in retrieval.structured_rejections:
            lines.append(
                f"- **{rejection.title}** — `{rejection.reason}` — "
                f"`{rejection.path}` — {_compact_preview(rejection.excerpt)}"
            )
    return "\n".join(lines)


def render_indicators(result: RagResult, config: AppConfig) -> str:
    state = evidence_state(result, config)
    verified = "sim" if result.verified else "não"
    return (
        f"**LLM chamado:** {'sim' if result.llm_calls else 'não'} "
        f"({result.llm_calls} chamada(s))  \n"
        f"**Resposta verificada:** {verified}  \n"
        f"**Estado da evidência:** {state}"
    )


def friendly_ui_error(error: Exception) -> str:
    message = str(error).strip() or error.__class__.__name__
    if isinstance(error, PermissionError):
        return f"Sem permissão para concluir a operação: {message}"
    if isinstance(error, (ConfigError, OllamaError, ValueError)):
        return message
    return message


def _integer_control(value: int | float, label: str) -> int:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{label} deve ser preenchido com um número inteiro.")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} deve ser um número inteiro.") from exc
    if parsed != value:
        raise ValueError(f"{label} deve ser um número inteiro.")
    return parsed


def _number_control(value: int | float, label: str) -> float:
    if value is None or isinstance(value, bool):
        raise ValueError(f"{label} deve ser preenchido com um número.")
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} deve ser um número.") from exc


def execute_chat_turn(
    service: RagService,
    *,
    question: str,
    history: Sequence[dict[str, Any]] | None,
    options: RagQueryOptions,
) -> tuple[RagResult, AppConfig, list[dict[str, Any]], str]:
    """Executa somente a pergunta atual; o histórico é usado apenas na apresentação."""
    result = service.query(question, options)
    session_config = service.effective_config(options)
    rendered = render_response(result)
    updated = [
        *list(history or []),
        {"role": "user", "content": question.strip()},
        {"role": "assistant", "content": rendered},
    ]
    return result, session_config, updated, rendered


def clear_visual_history() -> list[dict[str, Any]]:
    return []


def _blocked_paths(config: AppConfig | None) -> list[str]:
    paths = [
        DEFAULT_CONFIG_PATH,
        PROJECT_ROOT / "reports",
        PROJECT_ROOT / "data" / "chroma",
        PROJECT_ROOT / "eval" / "private_questions.yaml",
    ]
    if config is not None:
        paths.extend((config.vault_path, config.db_path))
    return list(dict.fromkeys(str(path.resolve(strict=False)) for path in paths))


def _evaluation_rows(summary: EvaluationSummary) -> list[list[Any]]:
    return [
        [
            record.case.question_id,
            record.status,
            record.case.expected_behavior,
            record.actual_behavior,
            record.llm_calls,
            record.accepted_chunks,
            round(record.minimum_distance, 6)
            if record.minimum_distance is not None
            else None,
            " · ".join(record.calibration_notes),
        ]
        for record in summary.records
    ]


def build_app(
    service: RagService | None = None,
    *,
    startup_error: str | None = None,
) -> gr.Blocks:
    if service is None and startup_error is None:
        try:
            service = RagService()
        except Exception as exc:
            startup_error = friendly_ui_error(exc)

    ready = service is not None
    config = service.config if service else None
    profiles = sorted(config.profiles) if config else ["lore", "all", "support"]
    default_profile = config.default_profile if config else "lore"
    banner = (
        "✅ **Execução local e somente leitura.** Nenhum conteúdo do vault é editado."
        if ready
        else "❌ **Configuração indisponível:** " + (startup_error or "erro desconhecido")
    )

    def handle_chat(
        question: str,
        history: Sequence[dict[str, Any]] | None,
        profile: str,
        verify: bool,
        debug: bool,
        top_k: int | float,
        max_distance: int | float,
        min_chunks: int | float,
    ):
        existing = list(history or [])
        try:
            if service is None:
                raise ConfigError(startup_error or "A configuração não pôde ser carregada.")
            options = RagQueryOptions(
                profile=profile,
                verify=verify,
                top_k=_integer_control(top_k, "top_k"),
                max_distance=_number_control(max_distance, "max_distance"),
                min_relevant_chunks=_integer_control(
                    min_chunks, "min_relevant_chunks"
                ),
            )
            result, session_config, updated, rendered = execute_chat_turn(
                service,
                question=question,
                history=existing,
                options=options,
            )
            rows = source_rows(result, session_config)
            debug_text = render_debug(result, session_config) if debug else ""
            return (
                updated,
                updated,
                "",
                rendered,
                render_indicators(result, session_config),
                rows,
                gr.Markdown(value=debug_text, visible=debug),
            )
        except Exception as exc:
            error = "**Erro:** " + friendly_ui_error(exc)
            updated = [
                *existing,
                {"role": "user", "content": (question or "").strip()},
                {"role": "assistant", "content": error},
            ]
            return (
                updated,
                updated,
                "",
                error,
                "**Operação não concluída.**",
                [],
                gr.Markdown(value="", visible=False),
            )

    def clear_chat():
        empty = clear_visual_history()
        return empty, empty, "", "", "", [], gr.Markdown(value="", visible=False)

    def handle_reindex(profile: str) -> str:
        try:
            if service is None:
                raise ConfigError(startup_error or "Configuração indisponível.")
            stats = service.reindex(profile)
            return (
                "### Indexação concluída\n\n"
                f"- Perfil: `{profile}`\n"
                f"- Notas elegíveis: {stats.files_eligible}\n"
                f"- Notas indexadas: {stats.files_indexed}\n"
                f"- Chunks: {stats.chunks}\n"
                f"- Vazias: {stats.empty_files}\n"
                f"- Excluídas: {stats.excluded_files}"
            )
        except Exception as exc:
            return "**Erro ao reindexar:** " + friendly_ui_error(exc)

    def handle_report(profile: str) -> str:
        try:
            if service is None:
                raise ConfigError(startup_error or "Configuração indisponível.")
            stats = service.generate_report(profile)
            return (
                "### Relatório gerado\n\n"
                f"- Path local: `{stats.output_path}`\n"
                f"- Notas analisadas: {stats.total_notes}\n"
                f"- Incluídas: {stats.included_notes}\n"
                f"- Excluídas: {stats.excluded_notes}"
            )
        except Exception as exc:
            return "**Erro ao gerar relatório:** " + friendly_ui_error(exc)

    def handle_evaluation(profile: str, limit: int | float, verify: bool):
        try:
            if service is None:
                raise ConfigError(startup_error or "Configuração indisponível.")
            parsed_limit = _integer_control(limit, "limit")
            summary = service.evaluate(
                profile=profile,
                verify=verify,
                limit=parsed_limit,
            )
            text = (
                f"### Avaliação concluída — `{profile}`\n\n"
                f"**PASS={summary.pass_count} · WARN={summary.warn_count} · "
                f"FAIL={summary.fail_count}**\n\n"
                f"Relatório local: `{summary.report_path}`"
            )
            return text, _evaluation_rows(summary)
        except Exception as exc:
            return "**Erro na avaliação:** " + friendly_ui_error(exc), []

    with gr.Blocks(title="Obsidian RAG local") as app:
        gr.Markdown("# Obsidian RAG local")
        gr.Markdown(banner)
        history_state = gr.State([])

        with gr.Tab("Chat"):
            with gr.Row():
                with gr.Column(scale=3):
                    chatbot = gr.Chatbot(
                        label="Conversa (histórico apenas visual)",
                        height=460,
                        allow_file_downloads=False,
                    )
                    question = gr.Textbox(
                        label="Pergunta",
                        placeholder="Pergunte algo que esteja documentado no vault…",
                        lines=2,
                        interactive=ready,
                    )
                    with gr.Row():
                        ask_button = gr.Button(
                            "Perguntar", variant="primary", interactive=ready
                        )
                        clear_button = gr.Button("Limpar conversa")
                with gr.Column(scale=1):
                    profile = gr.Dropdown(
                        profiles,
                        value=default_profile,
                        label="Perfil",
                        interactive=ready,
                    )
                    verify = gr.Checkbox(label="Verificar resposta", value=False)
                    debug = gr.Checkbox(label="Debug / mostrar contexto", value=False)
                    top_k = gr.Number(
                        label="top_k",
                        value=config.top_k if config else 8,
                        precision=0,
                        interactive=ready,
                    )
                    max_distance = gr.Number(
                        label="max_distance",
                        value=config.max_distance if config else 1.2,
                        interactive=ready,
                    )
                    min_chunks = gr.Number(
                        label="min_relevant_chunks",
                        value=config.min_relevant_chunks if config else 2,
                        precision=0,
                        interactive=ready,
                    )
                    gr.Markdown(
                        "Ajustes valem somente nesta sessão e nunca alteram `config.yaml`."
                    )

            indicators = gr.Markdown(label="Estado")
            final_response = gr.Markdown(label="Resposta final")
            sources = gr.Dataframe(
                headers=SOURCE_HEADERS,
                datatype=["str", "str", "str", "str", "str", "str", "str", "markdown"],
                value=[],
                interactive=False,
                wrap=True,
                label="Fontes e contexto",
            )
            debug_panel = gr.Markdown(value="", visible=False, label="Debug")

            chat_inputs = [
                question,
                history_state,
                profile,
                verify,
                debug,
                top_k,
                max_distance,
                min_chunks,
            ]
            chat_outputs = [
                history_state,
                chatbot,
                question,
                final_response,
                indicators,
                sources,
                debug_panel,
            ]
            ask_button.click(
                handle_chat,
                inputs=chat_inputs,
                outputs=chat_outputs,
                api_visibility="private",
                concurrency_id=RAG_CONCURRENCY_ID,
                concurrency_limit=1,
            )
            question.submit(
                handle_chat,
                inputs=chat_inputs,
                outputs=chat_outputs,
                api_visibility="private",
                concurrency_id=RAG_CONCURRENCY_ID,
                concurrency_limit=1,
            )
            clear_button.click(
                clear_chat,
                outputs=chat_outputs,
                api_visibility="private",
                queue=False,
            )

        with gr.Tab("Ações read-only"):
            action_profile = gr.Dropdown(
                profiles, value=default_profile, label="Perfil", interactive=ready
            )
            gr.Markdown(
                "Estas ações leem o vault. A indexação grava somente no ChromaDB; "
                "o relatório é salvo em `reports/`."
            )
            with gr.Row():
                reindex_button = gr.Button("Reindexar vault", interactive=ready)
                report_button = gr.Button("Gerar relatório do vault", interactive=ready)
            action_result = gr.Markdown()
            reindex_button.click(
                handle_reindex,
                inputs=action_profile,
                outputs=action_result,
                api_visibility="private",
                concurrency_id=RAG_CONCURRENCY_ID,
                concurrency_limit=1,
            )
            report_button.click(
                handle_report,
                inputs=action_profile,
                outputs=action_result,
                api_visibility="private",
                concurrency_id=RAG_CONCURRENCY_ID,
                concurrency_limit=1,
            )

        with gr.Tab("Avaliação privada"):
            with gr.Row():
                eval_profile = gr.Dropdown(
                    profiles, value=default_profile, label="Perfil", interactive=ready
                )
                eval_limit = gr.Number(
                    label="Limite de casos", value=5, precision=0, interactive=ready
                )
                eval_verify = gr.Checkbox(label="Verificar respostas", value=False)
            eval_button = gr.Button("Rodar avaliação privada", interactive=ready)
            eval_summary = gr.Markdown()
            eval_table = gr.Dataframe(
                headers=[
                    "ID",
                    "Status",
                    "Esperado",
                    "Observado",
                    "LLM calls",
                    "Chunks",
                    "Menor distância",
                    "Calibração",
                ],
                value=[],
                interactive=False,
                wrap=True,
                label="Resultados",
            )
            eval_button.click(
                handle_evaluation,
                inputs=[eval_profile, eval_limit, eval_verify],
                outputs=[eval_summary, eval_table],
                api_visibility="private",
                concurrency_id=RAG_CONCURRENCY_ID,
                concurrency_limit=1,
            )

    app.queue(api_open=False, default_concurrency_limit=1)
    return app


def launch_app(*, inbrowser: bool = True) -> None:
    try:
        config = load_config()
        service = RagService(config)
        startup_error = None
        host = config.ui_host
        port = config.ui_port
    except Exception as exc:
        config = None
        service = None
        startup_error = friendly_ui_error(exc)
        host = "127.0.0.1"
        port = 7860

    if host not in LOCAL_UI_HOSTS:
        raise ConfigError("A UI só pode usar um host local de loopback.")
    app = build_app(service, startup_error=startup_error)
    app.launch(
        server_name=host,
        server_port=port,
        share=False,
        inbrowser=inbrowser,
        allowed_paths=[],
        blocked_paths=_blocked_paths(config),
        footer_links=[],
        show_error=False,
        enable_monitoring=False,
        strict_cors=True,
    )


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Abre a interface local do RAG Obsidian.")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="não tenta abrir o navegador automaticamente",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = create_parser().parse_args(argv)
    try:
        launch_app(inbrowser=not args.no_browser)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:
        print(f"Erro ao iniciar a UI: {friendly_ui_error(exc)}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
