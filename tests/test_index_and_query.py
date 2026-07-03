from pathlib import Path
import tempfile
import unittest

import chromadb

from chat_vault import QueryError, _open_collection, clean_model_output
from index_vault import rebuild_index
from src.config import AppConfig, IndexProfile
from src.ollama_runtime import OllamaError


def make_config(root: Path, embedding_model: str = "embed-model") -> AppConfig:
    vault = root / "vault"
    vault.mkdir(exist_ok=True)
    return AppConfig(
        vault_path=vault,
        db_path=root / "chroma",
        collection_name="test_collection",
        chat_model="chat-model",
        embedding_model=embedding_model,
        chunk_size=100,
        chunk_overlap=10,
        top_k=3,
        max_distance=1.2,
        min_relevant_chunks=2,
        default_profile="lore",
        global_ignored_dirs=(),
        profiles={"lore": IndexProfile("lore", (), (), ())},
    )


def fake_embedder(_model: str, texts) -> list[list[float]]:
    return [[float(len(text)), 1.0] for text in texts]


class IndexAndQueryTests(unittest.TestCase):
    def test_embedding_failure_preserves_active_collection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = make_config(Path(directory))
            for index in range(17):
                (config.vault_path / f"nota-{index:02}.md").write_text(
                    f"conteúdo {index}", encoding="utf-8"
                )
            client = chromadb.PersistentClient(path=str(Path(directory) / "test-client"))
            old = client.create_collection(config.collection_name)
            old.add(ids=["old"], documents=["old"], embeddings=[[1.0, 0.0]])

            calls = 0

            def fail_after_first_batch(_model, texts):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OllamaError("falha simulada")
                return fake_embedder(_model, texts)

            with self.assertRaises(OllamaError):
                rebuild_index(
                    config,
                    client=client,
                    embedder=fail_after_first_batch,
                    show_progress=False,
                )

            active = client.get_collection(config.collection_name)
            self.assertEqual(active.get()["ids"], ["old"])
            self.assertFalse(any(c.name.startswith("staging_") for c in client.list_collections()))

    def test_think_blocks_are_removed_even_when_unclosed(self) -> None:
        self.assertEqual(clean_model_output("<think>segredo</think>Resposta"), "Resposta")
        self.assertEqual(clean_model_output("Resposta<think>segredo"), "Resposta")

    def test_successful_rebuild_replaces_active_collection(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = make_config(Path(directory))
            (config.vault_path / "nota.md").write_text("# Título\n\nconteúdo", encoding="utf-8")
            client = chromadb.PersistentClient(path=str(Path(directory) / "test-client"))
            old = client.create_collection(config.collection_name)
            old.add(ids=["old"], documents=["old"], embeddings=[[1.0, 0.0]])

            stats = rebuild_index(
                config, client=client, embedder=fake_embedder, show_progress=False
            )

            active = client.get_collection(config.collection_name)
            self.assertEqual(stats.chunks, 1)
            self.assertNotIn("old", active.get()["ids"])
            self.assertEqual(active.metadata["embedding_model"], "embed-model:latest")
            self.assertEqual(active.metadata["distance_metric"], "l2")
            self.assertEqual(active.metadata["profile"], "lore")
            self.assertEqual(active.configuration["hnsw"]["space"], "l2")

    def test_missing_database_has_clear_message(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = make_config(Path(directory))
            with self.assertRaisesRegex(QueryError, "index_vault.py"):
                _open_collection(config)

    def test_empty_and_incompatible_collections_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            config = make_config(Path(directory))
            client = chromadb.PersistentClient(path=str(config.db_path))
            client.create_collection(
                config.collection_name,
                metadata={"schema_version": 2, "embedding_model": "outro:latest", "profile": "lore"},
            )
            with self.assertRaisesRegex(QueryError, "vazio"):
                _open_collection(config)

            collection = client.get_collection(config.collection_name)
            collection.add(ids=["id"], documents=["doc"], embeddings=[[1.0, 0.0]])
            with self.assertRaisesRegex(QueryError, "outro:latest"):
                _open_collection(config)


if __name__ == "__main__":
    unittest.main()
