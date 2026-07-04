import os
from pathlib import Path
import tempfile
import unittest

from src.config import ConfigError, load_config, normalize_path, validate_vault


VALID_CONFIG = """
vault_path: vault
db_path: data/chroma
collection_name: test_collection
chat_model: chat-model
embedding_model: embed-model
chunk_size: 100
chunk_overlap: 10
top_k: 3
default_profile: lore
global_ignored_dirs:
  - Archive
profiles:
  lore:
    include_dirs: []
    exclude_dirs: []
    exclude_tags: []
  support:
    include_dirs: [Support]
    exclude_dirs: []
    exclude_tags: []
"""


class ConfigTests(unittest.TestCase):
    def test_windows_path_is_converted_for_wsl(self) -> None:
        result = normalize_path(
            r"C:\Users\Ana\Meu Vault",
            Path("/tmp"),
            running_in_wsl=True,
        )
        self.assertEqual(result, Path("/mnt/c/Users/Ana/Meu Vault"))

    def test_relative_paths_use_config_directory_not_cwd(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "vault").mkdir()
            config_path = root / "custom.yaml"
            config_path.write_text(VALID_CONFIG, encoding="utf-8")
            old_cwd = Path.cwd()
            try:
                os.chdir("/")
                config = load_config(config_path)
            finally:
                os.chdir(old_cwd)

            self.assertEqual(config.vault_path, root / "vault")
            self.assertEqual(config.db_path, root / "data/chroma")
            self.assertEqual(config.max_distance, 1.2)
            self.assertEqual(config.min_relevant_chunks, 2)
            self.assertEqual(config.default_profile, "lore")
            self.assertTrue(config.hybrid_search)
            self.assertEqual(config.parent_window, 1)
            self.assertTrue(config.wikilink_expansion)
            self.assertEqual(config.max_wikilink_expansions, 3)
            self.assertEqual(config.max_subqueries, 8)
            self.assertEqual(config.ui_host, "127.0.0.1")
            self.assertEqual(config.ui_port, 7860)
            self.assertIsNone(config.obsidian_vault_name)
            self.assertEqual(config.collection_for_profile("support"), "test_collection_support")

    def test_invalid_chunk_overlap_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(
                VALID_CONFIG.replace("chunk_overlap: 10", "chunk_overlap: 100"),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ConfigError, "chunk_overlap"):
                load_config(path)

    def test_invalid_db_path_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text(
                VALID_CONFIG.replace("db_path: data/chroma", "db_path: null"),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ConfigError, "db_path"):
                load_config(path)

    def test_invalid_relevance_settings_are_rejected(self) -> None:
        cases = (
            ("max_distance: -0.1\n", "max_distance"),
            ("max_distance: .inf\n", "max_distance"),
            ("min_relevant_chunks: 0\n", "min_relevant_chunks"),
            ("min_relevant_chunks: 4\n", "min_relevant_chunks"),
        )
        for addition, expected_message in cases:
            with self.subTest(addition=addition), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "config.yaml"
                path.write_text(VALID_CONFIG + addition, encoding="utf-8")
                with self.assertRaisesRegex(ConfigError, expected_message):
                    load_config(path)

    def test_invalid_retrieval_settings_are_rejected(self) -> None:
        cases = (
            ('hybrid_search: "enabled"\n', "hybrid_search"),
            ("parent_window: 4\n", "parent_window"),
            ("max_wikilink_expansions: -1\n", "max_wikilink_expansions"),
            ("max_subqueries: 17\n", "max_subqueries"),
        )
        for addition, expected_message in cases:
            with self.subTest(addition=addition), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "config.yaml"
                path.write_text(VALID_CONFIG + addition, encoding="utf-8")
                with self.assertRaisesRegex(ConfigError, expected_message):
                    load_config(path)

    def test_missing_vault_has_actionable_message(self) -> None:
        with self.assertRaisesRegex(ConfigError, "No WSL"):
            validate_vault(Path("/definitely/missing/vault"))

    def test_public_ui_host_and_invalid_port_are_rejected(self) -> None:
        cases = (
            ('ui_host: "0.0.0.0"\n', "ui_host"),
            ("ui_port: 70000\n", "ui_port"),
        )
        for addition, expected in cases:
            with self.subTest(addition=addition), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "config.yaml"
                path.write_text(VALID_CONFIG + addition, encoding="utf-8")
                with self.assertRaisesRegex(ConfigError, expected):
                    load_config(path)


if __name__ == "__main__":
    unittest.main()
