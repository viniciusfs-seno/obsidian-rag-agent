from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import unittest

from src.config import AppConfig, IndexProfile
from src.retrieval import MAX_CONTEXT_CHARACTERS, RetrievalEngine


class FakeCollection:
    def __init__(self, rows):
        self.rows = rows

    def get(self, include=None):
        return {
            "ids": [row[0] for row in self.rows],
            "documents": [row[1] for row in self.rows],
            "metadatas": [row[2] for row in self.rows],
            "embeddings": [row[3] for row in self.rows],
        }

    def query(self, query_embeddings, n_results, include=None):
        result_ids = []
        result_distances = []
        for query in query_embeddings:
            ranked = sorted(
                (
                    (sum((a - b) ** 2 for a, b in zip(query, row[3])), row[0])
                    for row in self.rows
                ),
                key=lambda item: (item[0], item[1]),
            )[:n_results]
            result_distances.append([item[0] for item in ranked])
            result_ids.append([item[1] for item in ranked])
        return {"ids": result_ids, "distances": result_distances}


def metadata(
    path: str,
    title: str,
    index: int = 0,
    count: int = 1,
    *,
    aliases=(),
    wikilinks=(),
):
    return {
        "path": path,
        "title": title,
        "chunk_index": index,
        "chunk_count": count,
        "aliases": json.dumps(aliases),
        "wikilinks": json.dumps(wikilinks),
        "tags": "[]",
    }


def make_config(**changes) -> AppConfig:
    base = AppConfig(
        vault_path=Path("/vault"),
        db_path=Path("/db"),
        collection_name="collection",
        chat_model="chat",
        embedding_model="embed",
        chunk_size=100,
        chunk_overlap=10,
        top_k=1,
        max_distance=1.2,
        min_relevant_chunks=1,
        default_profile="lore",
        global_ignored_dirs=(),
        profiles={"lore": IndexProfile("lore", (), (), ())},
        parent_window=0,
        wikilink_expansion=False,
        max_wikilink_expansions=0,
        max_subqueries=8,
    )
    return replace(base, **changes)


def embedder(_model, texts):
    return [[0.0, 0.0] for _ in texts]


def distractors():
    values = (0.1, 0.2, 0.3, 0.35)
    return [
        (
            f"d{index}",
            "texto sem relação",
            metadata(f"Notas/Distrator {index}.md", f"Distrator {index}"),
            [value, 0.0],
        )
        for index, value in enumerate(values)
    ]


class RetrievalTests(unittest.TestCase):
    def test_text_search_recovers_title_outside_vector_pool(self) -> None:
        rows = distractors() + [
            (
                "target",
                "descrição explícita",
                metadata("Notas/Entidade Aurora.md", "Entidade Aurora"),
                [0.4, 0.0],
            )
        ]
        engine = RetrievalEngine(make_config(), FakeCollection(rows), "l2", "lore")

        result = engine.retrieve("Quem é Entidade Aurora?", embedder)

        self.assertEqual(result.relevant_chunks[0].chunk_id, "target")
        self.assertIn("title", result.relevant_chunks[0].sources)
        self.assertIn("vector", result.candidates[-1].sources if result.candidates else ())

    def test_alias_search_and_boost_are_applied(self) -> None:
        rows = distractors() + [
            (
                "target",
                "descrição explícita",
                metadata(
                    "Notas/Pessoa Um.md",
                    "Pessoa Um",
                    aliases=("Guardião Âmbar",),
                ),
                [math.sqrt(0.14), 0.0],
            )
        ]
        engine = RetrievalEngine(make_config(), FakeCollection(rows), "l2", "lore")

        result = engine.retrieve("Quem é o Guardião Âmbar?", embedder)

        self.assertEqual(result.relevant_chunks[0].chunk_id, "target")
        self.assertIn("alias", result.relevant_chunks[0].sources)
        self.assertIn("alias", result.relevant_chunks[0].boost_reasons)

    def test_text_match_never_crosses_distance_threshold(self) -> None:
        rows = [
            (
                "target",
                "descrição",
                metadata("Notas/Entidade Aurora.md", "Entidade Aurora"),
                [1.2, 0.0],
            )
        ]
        engine = RetrievalEngine(make_config(), FakeCollection(rows), "l2", "lore")

        result = engine.retrieve("Entidade Aurora", embedder)

        self.assertEqual(result.relevant_chunks, ())
        self.assertFalse(result.candidates[0].threshold_passed)

    def test_decomposition_uses_entities_without_nested_duplicates(self) -> None:
        rows = [
            ("a", "texto", metadata("Notas/Aurora Vale.md", "Aurora Vale"), [0.1, 0.0]),
            ("b", "texto", metadata("Notas/Cidade Âmbar.md", "Cidade Âmbar"), [0.2, 0.0]),
        ]
        engine = RetrievalEngine(make_config(), FakeCollection(rows), "l2", "lore")

        queries = engine.decompose_question(
            "Explique a relação entre Aurora Vale e Cidade Âmbar."
        )

        self.assertIn("Aurora Vale", queries)
        self.assertIn("Cidade Âmbar", queries)
        self.assertNotIn("Aurora", queries)
        self.assertTrue(any("Aurora Vale" in item and "Cidade Âmbar" in item for item in queries))

    def test_broad_question_uses_common_path_anchor(self) -> None:
        rows = [
            (
                "a",
                "primeiro",
                metadata("Campanha/Arcos/2024/Arco Um/A.md", "A"),
                [0.1, 0.0],
            ),
            (
                "b",
                "segundo",
                metadata("Campanha/Arcos/2024/Arco Dois/B.md", "B"),
                [0.2, 0.0],
            ),
        ]
        engine = RetrievalEngine(make_config(), FakeCollection(rows), "l2", "lore")

        queries = engine.decompose_question("Quais arcos de 2024 estão registrados?")

        self.assertIn("CAMINHO: Campanha/Arcos/2024", queries)

    def test_parent_retrieval_is_auxiliary_and_not_citable(self) -> None:
        rows = [
            ("n0", "antes", metadata("Notas/A.md", "A", 0, 3), [1.5, 0.0]),
            ("n1", "principal", metadata("Notas/A.md", "A", 1, 3), [0.1, 0.0]),
            ("n2", "depois", metadata("Notas/A.md", "A", 2, 3), [1.4, 0.0]),
        ]
        config = make_config(parent_window=1)
        engine = RetrievalEngine(config, FakeCollection(rows), "l2", "lore")

        result = engine.retrieve("A", embedder)

        self.assertEqual(result.relevant_chunks[0].chunk_id, "n1")
        self.assertEqual({item.chunk_id for item in result.auxiliary_chunks}, {"n0", "n2"})
        self.assertTrue(all(item.evidence_id is None for item in result.auxiliary_chunks))
        self.assertTrue(all(item.auxiliary_kind == "parent" for item in result.auxiliary_chunks))

    def test_wikilink_expansion_is_auxiliary_above_threshold(self) -> None:
        rows = [
            (
                "a",
                "principal",
                metadata("Notas/A.md", "A", wikilinks=("Nota Ligada",)),
                [0.1, 0.0],
            ),
            (
                "b",
                "contexto ligado",
                metadata("Notas/Nota Ligada.md", "Nota Ligada"),
                [1.2, 0.0],
            ),
        ]
        config = make_config(wikilink_expansion=True, max_wikilink_expansions=1)
        engine = RetrievalEngine(config, FakeCollection(rows), "l2", "lore")

        result = engine.retrieve("A", embedder)

        linked = next(item for item in result.auxiliary_chunks if item.chunk_id == "b")
        self.assertEqual(linked.auxiliary_kind, "wikilink")
        self.assertIsNone(linked.evidence_id)
        self.assertFalse(linked.threshold_passed)

    def test_ambiguity_is_reported_without_choosing_a_path(self) -> None:
        rows = [
            (
                "a",
                "primeiro",
                metadata("Notas/A.md", "Sentinela A", aliases=("Oráculo",)),
                [0.1, 0.0],
            ),
            (
                "b",
                "segundo",
                metadata("Notas/B.md", "Sentinela B", aliases=("Oráculo",)),
                [0.2, 0.0],
            ),
        ]
        engine = RetrievalEngine(make_config(), FakeCollection(rows), "l2", "lore")

        result = engine.retrieve("Quem é Oráculo?", embedder)

        self.assertEqual(len(result.ambiguities), 1)
        self.assertEqual(result.ambiguities[0].paths, ("Notas/A.md", "Notas/B.md"))

    def test_auxiliary_context_respects_character_budget(self) -> None:
        large = "x" * (MAX_CONTEXT_CHARACTERS // 2 + 100)
        rows = [
            ("n0", large, metadata("Notas/A.md", "A", 0, 3), [1.5, 0.0]),
            ("n1", "principal", metadata("Notas/A.md", "A", 1, 3), [0.1, 0.0]),
            ("n2", large, metadata("Notas/A.md", "A", 2, 3), [1.4, 0.0]),
        ]
        engine = RetrievalEngine(
            make_config(parent_window=1), FakeCollection(rows), "l2", "lore"
        )

        result = engine.retrieve("A", embedder)

        self.assertEqual(sum(item.context_included for item in result.auxiliary_chunks), 1)


if __name__ == "__main__":
    unittest.main()
