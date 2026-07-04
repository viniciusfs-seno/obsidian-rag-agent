from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import RLock

from chat_vault import RagResult, RagSession, ask, prepare_session
from index_vault import IndexStats, rebuild_index
from src.config import (
    AppConfig,
    load_config,
    validate_vault,
    with_retrieval_overrides,
)
from src.evaluation import EvaluationSummary, run_evaluation
from src.ollama_runtime import ensure_models
from vault_report import ReportStats, run as run_vault_report


@dataclass(frozen=True, slots=True)
class RagQueryOptions:
    profile: str | None = None
    verify: bool = False
    top_k: int | None = None
    max_distance: float | None = None
    min_relevant_chunks: int | None = None


class RagService:
    """Fachada compartilhada pela CLI/UI, sem dependência de Gradio."""

    def __init__(self, config: AppConfig | None = None) -> None:
        self.config = config or load_config()
        self._sessions: dict[tuple[str, int, float, int], RagSession] = {}
        self._operation_lock = RLock()

    def effective_config(self, options: RagQueryOptions) -> AppConfig:
        return with_retrieval_overrides(
            self.config,
            top_k=options.top_k,
            max_distance=options.max_distance,
            min_relevant_chunks=options.min_relevant_chunks,
        )

    def _session_unlocked(self, options: RagQueryOptions) -> RagSession:
        config = self.effective_config(options)
        profile = config.get_profile(options.profile).name
        key = (
            profile,
            config.top_k,
            config.max_distance,
            config.min_relevant_chunks,
        )
        session = self._sessions.get(key)
        if session is None:
            session = prepare_session(profile, config=config)
            self._sessions[key] = session
        return session

    def query(self, question: str, options: RagQueryOptions) -> RagResult:
        clean_question = question.strip() if isinstance(question, str) else ""
        if not clean_question:
            raise ValueError("Digite uma pergunta antes de consultar o vault.")
        with self._operation_lock:
            session = self._session_unlocked(options)
            return ask(
                clean_question,
                verify=options.verify,
                profile_name=session.engine.profile_name,
                session=session,
            )

    def invalidate_sessions(self, profile: str | None = None) -> None:
        with self._operation_lock:
            if profile is None:
                self._sessions.clear()
                return
            selected = self.config.get_profile(profile).name
            self._sessions = {
                key: value
                for key, value in self._sessions.items()
                if key[0] != selected
            }

    def reindex(self, profile: str | None = None) -> IndexStats:
        with self._operation_lock:
            validate_vault(self.config.vault_path)
            selected = self.config.get_profile(profile).name
            ensure_models([self.config.embedding_model])
            stats = rebuild_index(self.config, profile_name=selected)
            self.invalidate_sessions(selected)
            return stats

    def generate_report(self, profile: str | None = None) -> ReportStats:
        with self._operation_lock:
            return run_vault_report(profile, config=self.config)

    def evaluate(
        self,
        *,
        profile: str = "lore",
        verify: bool = False,
        limit: int | None = None,
        question_id: str | None = None,
        questions_path: Path | str | None = None,
    ) -> EvaluationSummary:
        with self._operation_lock:
            options = RagQueryOptions(profile=profile, verify=verify)
            session = self._session_unlocked(options)

            def query(question: str, verify_answer: bool) -> RagResult:
                return ask(
                    question,
                    verify=verify_answer,
                    profile_name=profile,
                    session=session,
                )

            return run_evaluation(
                profile=profile,
                verify=verify,
                limit=limit,
                question_id=question_id,
                questions_path=questions_path,
                session=session,
                query=query,
            )
