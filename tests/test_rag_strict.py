from io import StringIO
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import Mock
from unittest.mock import patch

from rich.console import Console

from chat_vault import (
    QueryError,
    RagAnswer,
    UnsupportedEvidenceError,
    _generate_draft,
    answer_from_retrieval,
    create_parser,
    parse_retrieval_results,
    parse_structured_answer,
    render_response,
    show_debug,
)
from src.config import AppConfig, IndexProfile
from src.retrieval import StructuredRejection


def make_config() -> AppConfig:
    return AppConfig(
        vault_path=Path("/vault"),
        db_path=Path("/db"),
        collection_name="collection",
        chat_model="chat-model",
        embedding_model="embed-model",
        chunk_size=100,
        chunk_overlap=10,
        top_k=3,
        max_distance=1.2,
        min_relevant_chunks=2,
        default_profile="lore",
        global_ignored_dirs=(),
        profiles={"lore": IndexProfile("lore", (), (), ())},
    )


def make_results(distances: list[float]) -> dict:
    return {
        "documents": [[f"conteúdo explícito {index}" for index in range(len(distances))]],
        "metadatas": [[
            {
                "path": f"Notas/Nota {index}.md",
                "title": f"Nota {index}",
                "chunk_index": index,
            }
            for index in range(len(distances))
        ]],
        "distances": [distances],
    }


class StrictRagTests(unittest.TestCase):
    def test_threshold_is_inclusive_and_preserves_raw_distances(self) -> None:
        retrieval = parse_retrieval_results(
            make_results([1.2, 1.20001, 0.5]), max_distance=1.2
        )

        self.assertEqual([c.distance for c in retrieval.candidates], [0.5, 1.2, 1.20001])
        self.assertEqual([c.distance for c in retrieval.relevant_chunks], [0.5, 1.2])
        self.assertEqual([c.evidence_id for c in retrieval.relevant_chunks], ["E1", "E2"])

    def test_title_boost_reorders_but_never_crosses_threshold(self) -> None:
        results = make_results([0.8, 0.9, 1.25])
        results["metadatas"][0][1]["title"] = "Personagem Exemplo"
        results["metadatas"][0][2]["title"] = "Personagem Exemplo"

        retrieval = parse_retrieval_results(
            results,
            1.2,
            question="Quem é o Personagem Exemplo?",
            top_k=3,
        )

        self.assertEqual(retrieval.candidates[0].title, "Personagem Exemplo")
        self.assertEqual(retrieval.candidates[0].distance, 0.9)
        self.assertIn("título/arquivo", retrieval.candidates[0].boost_reasons)
        rejected = next(chunk for chunk in retrieval.candidates if chunk.distance == 1.25)
        self.assertFalse(rejected.relevant)

    def test_lore_defense_blocks_support_path_even_if_distance_passes(self) -> None:
        results = make_results([0.5])
        results["metadatas"][0][0]["path"] = "98 - Links Pendentes/Falso.md"
        retrieval = parse_retrieval_results(results, 1.2, profile_name="lore")

        self.assertEqual(retrieval.relevant_chunks, ())
        self.assertIn("bloqueado-perfil-lore", retrieval.candidates[0].boost_reasons)

    def test_zero_relevant_chunks_never_calls_model(self) -> None:
        config = make_config()
        retrieval = parse_retrieval_results(make_results([1.3, 1.4]), 1.2)
        generator = Mock(side_effect=AssertionError("não deveria ser chamado"))
        verifier = Mock(side_effect=AssertionError("não deveria ser chamado"))

        result = answer_from_retrieval(
            config,
            "Qual é a capital da França?",
            retrieval,
            verify=True,
            generator=generator,
            verifier=verifier,
        )

        generator.assert_not_called()
        verifier.assert_not_called()
        self.assertIn("Não encontrei evidência suficiente", result.answer.answer)
        self.assertEqual(result.answer.evidence_ids, ())
        self.assertFalse(result.verified)
        self.assertEqual(result.llm_calls, 0)

    def test_sufficient_context_returns_structured_sections(self) -> None:
        config = make_config()
        retrieval = parse_retrieval_results(make_results([0.7, 0.9]), 1.2)

        def generator(_config, _question, _chunks, low_evidence):
            self.assertFalse(low_evidence)
            return RagAnswer(
                answer="Fato explicitamente apoiado.",
                evidence_ids=("E1", "E2"),
                limitations=("A data não aparece nos trechos.",),
            )

        result = answer_from_retrieval(
            config, "pergunta", retrieval, generator=generator
        )
        rendered = render_response(result)

        self.assertIn("## Resposta baseada nas notas", rendered)
        self.assertIn("## Evidências usadas", rendered)
        self.assertIn("## Limitações / pontos não encontrados", rendered)
        self.assertIn("## Notas consultadas", rendered)
        self.assertIn("[E1]", rendered)

    def test_retrieval_limitations_are_always_rendered(self) -> None:
        config = make_config()
        retrieval = replace(
            parse_retrieval_results(make_results([0.7, 0.9]), 1.2),
            limitations=("A lista estruturada foi truncada.",),
        )

        result = answer_from_retrieval(
            config,
            "Liste os líderes atuais.",
            retrieval,
            generator=lambda *_args: RagAnswer("Lista apoiada.", ("E1",), ()),
        )

        self.assertIn("A lista estruturada foi truncada.", result.answer.limitations)

    def test_structured_exact_listing_is_rendered_without_llm(self) -> None:
        config = make_config()
        base = parse_retrieval_results(make_results([1.3, 1.4]), 1.2)
        exact_chunks = tuple(
            replace(
                chunk,
                relevant=True,
                evidence_id=f"E{index}",
                sources=("structured_exact",),
                structured_reason="exact_role_match",
                structured_excerpt=f"Titular {index} é o Líder do Distrito {index}.",
            )
            for index, chunk in enumerate(base.candidates, start=1)
        )
        retrieval = replace(
            base,
            relevant_chunks=exact_chunks,
            candidates=exact_chunks,
            limitations=("A lista pode não ser completa.",),
        )
        generator = Mock(side_effect=AssertionError("não deveria ser chamado"))

        result = answer_from_retrieval(
            config,
            "Quem são os líderes atuais?",
            retrieval,
            generator=generator,
        )

        generator.assert_not_called()
        self.assertEqual(result.llm_calls, 0)
        self.assertIn("Titular 1", result.answer.answer)
        self.assertIn("Distrito 2", result.answer.answer)
        self.assertEqual(result.answer.evidence_ids, ("E1", "E2"))

    def test_low_context_adds_caution_warning(self) -> None:
        config = make_config()
        retrieval = parse_retrieval_results(make_results([0.9, 1.3]), 1.2)

        def generator(_config, _question, _chunks, low_evidence):
            self.assertTrue(low_evidence)
            return RagAnswer("Fato limitado.", ("E1",), ())

        result = answer_from_retrieval(
            config, "pergunta", retrieval, generator=generator
        )

        self.assertIn("Evidência limitada", result.answer.limitations[0])
        self.assertIn("mínimo configurado é 2", result.answer.limitations[0])

    def test_unsupported_evidence_fails_closed(self) -> None:
        config = make_config()
        retrieval = parse_retrieval_results(make_results([0.7, 0.8]), 1.2)

        def generator(_config, _question, _chunks, _low_evidence):
            raise UnsupportedEvidenceError("ID inventado")

        result = answer_from_retrieval(
            config, "pergunta", retrieval, generator=generator
        )

        self.assertIn("Não encontrei evidência suficiente", result.answer.answer)
        self.assertNotIn("ID inventado", render_response(result))

    def test_speculative_bridge_is_discarded(self) -> None:
        config = make_config()
        retrieval = parse_retrieval_results(make_results([0.7, 0.8]), 1.2)

        def generator(_config, _question, _chunks, _low_evidence):
            return RagAnswer(
                "Os fatos podem indicar uma ligação secreta.",
                ("E1",),
                (),
            )

        result = answer_from_retrieval(
            config, "pergunta relacional", retrieval, generator=generator
        )

        self.assertFalse(result.answer.answerable)
        self.assertIn("linguagem inferencial", result.answer.limitations[0])
        self.assertNotIn("ligação secreta", render_response(result))

    def test_invalid_json_and_unknown_evidence_ids_are_rejected(self) -> None:
        with self.assertRaises(QueryError):
            parse_structured_answer("não é json", ["E1"])
        with self.assertRaises(UnsupportedEvidenceError):
            parse_structured_answer(
                '{"answerable":true,"answer":"invenção","evidence_ids":["E99"],"limitations":[]}',
                ["E1"],
            )

    def test_model_can_fail_closed_when_context_is_not_answerable(self) -> None:
        answer = parse_structured_answer(
            '{"answerable":false,"answer":"sem base","evidence_ids":[],"limitations":["ausente"]}',
            ["E1"],
        )

        self.assertFalse(answer.answerable)
        self.assertEqual(answer.evidence_ids, ())

    def test_question_stays_after_context_to_avoid_truncation(self) -> None:
        config = make_config()
        chunks = parse_retrieval_results(make_results([0.7]), 1.2).relevant_chunks
        expected = RagAnswer("Resposta.", ("E1",), ())

        with patch("chat_vault._call_structured_model", return_value=expected) as call:
            result = _generate_draft(config, "Quem é a pessoa?", chunks, True)

        prompt = call.call_args.args[1][1]["content"]
        self.assertEqual(result, expected)
        self.assertGreater(
            prompt.rfind("PERGUNTA DO USUÁRIO"),
            prompt.rfind("CONTEXTO_RECUPERADO"),
        )
        self.assertIn('"distance_l2": 0.7', prompt)

    def test_verification_replaces_draft(self) -> None:
        config = make_config()
        retrieval = parse_retrieval_results(make_results([0.7, 0.8]), 1.2)

        def generator(_config, _question, _chunks, _low_evidence):
            return RagAnswer("Rascunho impreciso.", ("E1",), ())

        def verifier(_config, _question, _chunks, draft):
            self.assertEqual(draft.answer, "Rascunho impreciso.")
            return RagAnswer("Resposta corrigida.", ("E2",), ("Algo foi removido.",))

        result = answer_from_retrieval(
            config,
            "pergunta",
            retrieval,
            verify=True,
            generator=generator,
            verifier=verifier,
        )

        self.assertTrue(result.verified)
        self.assertEqual(result.llm_calls, 2)
        self.assertEqual(result.answer.answer, "Resposta corrigida.")
        self.assertNotIn("Rascunho impreciso", render_response(result))

    def test_verification_failure_does_not_fall_back_to_draft(self) -> None:
        config = make_config()
        retrieval = parse_retrieval_results(make_results([0.7, 0.8]), 1.2)
        generator = Mock(return_value=RagAnswer("Rascunho.", ("E1",), ()))
        verifier = Mock(side_effect=QueryError("verificação falhou"))

        with self.assertRaisesRegex(QueryError, "verificação falhou"):
            answer_from_retrieval(
                config,
                "pergunta",
                retrieval,
                verify=True,
                generator=generator,
                verifier=verifier,
            )

    def test_debug_lists_accepted_and_rejected_candidates(self) -> None:
        config = make_config()
        retrieval = parse_retrieval_results(make_results([0.7, 1.3]), 1.2)
        exact = replace(
            retrieval.candidates[0],
            sources=("structured_exact",),
            structured_reason="exact_role_match",
            structured_excerpt="Orion é o Barão Industrial.",
            promoted_from="parent",
        )
        retrieval = replace(
            retrieval,
            candidates=(exact, retrieval.candidates[1]),
            relevant_chunks=(exact,),
            structured_queries=("barão Fortaleza Âmbar",),
            structured_rejections=(
                StructuredRejection(
                    "Lina Antiga",
                    "Notas/Lina.md",
                    "status histórico: morta",
                    "Lina foi a Baronesa.",
                ),
            ),
        )
        stream = StringIO()
        output = Console(file=stream, color_system=None, width=120)

        show_debug(
            config,
            "minha pergunta",
            retrieval,
            verify=True,
            output_console=output,
        )
        text = stream.getvalue()

        self.assertIn("minha pergunta", text)
        self.assertIn("Métrica: l2", text)
        self.assertIn("Distância: 0.700000", text)
        self.assertIn("ACEITO", text)
        self.assertIn("REJEITADO", text)
        self.assertIn("Prévia: conteúdo explícito", text)
        self.assertIn("Origem: structured_exact", text)
        self.assertIn("Match estruturado: exact_role_match", text)
        self.assertIn("Promovido de auxiliar: parent", text)
        self.assertIn("Rejeição histórica", text)

    def test_cli_aliases_enable_same_debug_mode(self) -> None:
        parser = create_parser()
        debug = parser.parse_args(["--debug", "pergunta"])
        context = parser.parse_args(["--show-context", "pergunta"])

        self.assertTrue(debug.debug)
        self.assertTrue(context.debug)


if __name__ == "__main__":
    unittest.main()
