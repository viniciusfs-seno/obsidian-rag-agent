from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from chat_vault import RagAnswer, RagResult
from index_vault import IndexStats
from src.config import AppConfig, ConfigError, IndexProfile
from src.rag_service import RagQueryOptions, RagService
from src.retrieval import RetrievalResult, RetrievedChunk, StructuredRejection
from ui_gradio import (
    clear_visual_history,
    evidence_state,
    execute_chat_turn,
    render_debug,
    safe_obsidian_uri,
    source_rows,
)


def make_config(vault: Path = Path("/vault")) -> AppConfig:
    return AppConfig(
        vault_path=vault,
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
        obsidian_vault_name="Vault Fictício",
    )


def make_result(*, answerable: bool = True, relevant_count: int = 1) -> RagResult:
    principal = tuple(
        RetrievedChunk(
            rank=index,
            document="Fato fictício.",
            path=f"01 - Campanha/Entidade {index}.md",
            title=f"Entidade {index}",
            chunk_index=0,
            distance=0.7,
            score=0.5,
            relevant=True,
            profile="lore",
            evidence_id=f"E{index}",
            chunk_id=f"id-{index}",
            sources=("title", "vector"),
            threshold_passed=True,
        )
        for index in range(1, relevant_count + 1)
    )
    auxiliary = RetrievedChunk(
        rank=0,
        document="Contexto vizinho.",
        path="01 - Campanha/Entidade 1.md",
        title="Entidade 1",
        chunk_index=1,
        distance=0.9,
        score=0.9,
        relevant=False,
        profile="lore",
        chunk_id="aux-1",
        sources=("wikilink",),
        threshold_passed=True,
        auxiliary_kind="parent",
    )
    retrieval = RetrievalResult(
        "l2", principal, principal, (auxiliary,) if principal else ()
    )
    answer = RagAnswer(
        "Resposta fictícia." if answerable else "Sem evidência.",
        tuple(chunk.evidence_id for chunk in principal) if answerable else (),
        (),
        answerable=answerable,
    )
    return RagResult(retrieval, answer, False, 1 if principal else 0)


class RagServiceTests(unittest.TestCase):
    def test_overrides_are_temporary_and_validated(self) -> None:
        service = RagService(make_config())
        changed = service.effective_config(
            RagQueryOptions(top_k=5, max_distance=0.9, min_relevant_chunks=1)
        )

        self.assertEqual((changed.top_k, changed.max_distance), (5, 0.9))
        self.assertEqual(service.config.top_k, 3)
        with self.assertRaises(ConfigError):
            service.effective_config(
                RagQueryOptions(top_k=1, min_relevant_chunks=2)
            )

    def test_session_cache_and_profile_invalidation(self) -> None:
        service = RagService(make_config())
        fake = SimpleNamespace(
            config=service.config,
            engine=SimpleNamespace(profile_name="lore"),
        )
        options = RagQueryOptions(profile="lore")
        with patch("src.rag_service.prepare_session", return_value=fake) as prepare, patch(
            "src.rag_service.ask", return_value=make_result()
        ):
            service.query("Primeira?", options)
            service.query("Segunda?", options)
            self.assertEqual(prepare.call_count, 1)
            service.invalidate_sessions("lore")
            service.query("Terceira?", options)
            self.assertEqual(prepare.call_count, 2)

    def test_operations_are_serialized(self) -> None:
        service = RagService(make_config())
        options = RagQueryOptions(profile="lore")
        key = ("lore", 3, 1.2, 2)
        service._sessions[key] = SimpleNamespace(
            config=service.config,
            engine=SimpleNamespace(profile_name="lore"),
        )
        active = 0
        maximum = 0
        guard = threading.Lock()

        def slow_ask(*args, **kwargs):
            nonlocal active, maximum
            with guard:
                active += 1
                maximum = max(maximum, active)
            time.sleep(0.04)
            with guard:
                active -= 1
            return make_result()

        with patch("src.rag_service.ask", side_effect=slow_ask):
            with ThreadPoolExecutor(max_workers=2) as executor:
                list(executor.map(lambda q: service.query(q, options), ("A?", "B?")))
        self.assertEqual(maximum, 1)

    def test_successful_reindex_invalidates_cached_profile(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            service = RagService(make_config(Path(directory)))
            key = ("lore", 3, 1.2, 2)
            service._sessions[key] = SimpleNamespace()
            expected = IndexStats(1, 1, 1, 0, 0, 2)
            with patch("src.rag_service.ensure_models"), patch(
                "src.rag_service.rebuild_index", return_value=expected
            ):
                actual = service.reindex("lore")

            self.assertEqual(actual, expected)
            self.assertNotIn(key, service._sessions)


class UiHelpersTests(unittest.TestCase):
    def test_obsidian_uri_is_encoded_and_rejects_unsafe_paths(self) -> None:
        uri = safe_obsidian_uri("Vault de Teste", "01 - Campanha/Nota Áurea.md")
        self.assertEqual(
            uri,
            "obsidian://open?vault=Vault%20de%20Teste&file=01%20-%20Campanha%2FNota%20%C3%81urea.md",
        )
        for path in ("../segredo.md", "/vault/nota.md", r"C:\\vault\\nota.md"):
            with self.subTest(path=path):
                self.assertIsNone(safe_obsidian_uri("Vault", path))

    def test_sources_distinguish_principal_auxiliary_and_citation(self) -> None:
        result = make_result()
        rows = source_rows(result, make_config())

        self.assertEqual(rows[0][5:7], ["evidência principal", "citada"])
        self.assertEqual(rows[1][5:7], ["auxiliar", "não citável"])
        self.assertEqual(rows[0][4], "mixed")

    def test_ui_displays_structured_source_and_historical_rejection(self) -> None:
        base = make_result()
        exact = replace(
            base.retrieval.relevant_chunks[0],
            distance=None,
            sources=("structured_exact", "text"),
            structured_reason="exact_role_match",
            structured_excerpt="Orion Vale é o Barão Industrial.",
            promoted_from="parent",
        )
        retrieval = replace(
            base.retrieval,
            candidates=(exact,),
            relevant_chunks=(exact,),
            auxiliary_chunks=(),
            structured_queries=("barão Fortaleza Âmbar",),
            structured_rejections=(
                StructuredRejection(
                    "Lina Antiga",
                    "Notas/Lina Antiga.md",
                    "status histórico: morta",
                    "Lina foi a antiga Baronesa.",
                ),
            ),
        )
        result = replace(base, retrieval=retrieval)

        rows = source_rows(result, make_config())
        debug = render_debug(result, make_config())

        self.assertEqual(rows[0][3:7], ["N/A", "structured_exact", "evidência principal", "citada"])
        self.assertIn("exact_role_match", debug)
        self.assertIn("promovido de parent", debug)
        self.assertIn("Rejeições históricas", debug)

    def test_evidence_states(self) -> None:
        config = make_config()
        self.assertEqual(evidence_state(make_result(relevant_count=2), config), "suficiente")
        self.assertEqual(evidence_state(make_result(relevant_count=1), config), "limitada")
        self.assertEqual(
            evidence_state(make_result(answerable=False, relevant_count=0), config),
            "insuficiente",
        )

    def test_history_is_visual_only_and_clear_is_local(self) -> None:
        result = make_result()

        class FakeService:
            config = make_config()

            def __init__(self):
                self.calls = []

            def query(self, question, options):
                self.calls.append((question, options))
                return result

            def effective_config(self, options):
                return self.config

        service = FakeService()
        history = [{"role": "user", "content": "Pergunta antiga privada"}]
        _, _, updated, _ = execute_chat_turn(
            service,
            question="Pergunta atual?",
            history=history,
            options=RagQueryOptions(profile="lore"),
        )

        self.assertEqual(service.calls[0][0], "Pergunta atual?")
        self.assertNotIn("Pergunta antiga", service.calls[0][0])
        self.assertEqual(len(updated), 3)
        self.assertEqual(clear_visual_history(), [])

    def test_launch_security_is_explicit_in_source(self) -> None:
        source = (Path(__file__).parents[1] / "ui_gradio.py").read_text(encoding="utf-8")
        self.assertIn("share=False", source)
        self.assertIn("allowed_paths=[]", source)
        self.assertIn('api_visibility="private"', source)
        self.assertNotIn('server_name="0.0.0.0"', source)


if __name__ == "__main__":
    unittest.main()
