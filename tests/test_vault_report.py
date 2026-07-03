from pathlib import Path
import tempfile
import unittest

from src.config import AppConfig, IndexProfile
from vault_report import ReportError, _outside_vault, build_report


class VaultReportTests(unittest.TestCase):
    def test_report_contains_integrity_sections_and_exclusion_reasons(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            vault = root / "vault"
            (vault / "01 - Campanha").mkdir(parents=True)
            (vault / "98 - Links Pendentes").mkdir()
            (vault / "01 - Campanha" / "A.md").write_text(
                "---\ntags: [lore]\naliases: [Duplicado]\n---\n# A\n[[Inexistente]]",
                encoding="utf-8",
            )
            (vault / "01 - Campanha" / "B.md").write_text(
                "---\ntags: [lore]\naliases: [Duplicado]\n---\n# B",
                encoding="utf-8",
            )
            (vault / "98 - Links Pendentes" / "Suporte.md").write_text(
                "---\ntags: [ignorar-rag]\n---\n# Suporte",
                encoding="utf-8",
            )
            profile = IndexProfile(
                "lore",
                ("01 - Campanha",),
                ("98 - Links Pendentes",),
                ("ignorar-rag",),
            )
            config = AppConfig(
                vault_path=vault,
                db_path=root / "db",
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
                profiles={"lore": profile},
            )

            report, included, excluded = build_report(config, "lore")

            self.assertEqual((included, excluded), (2, 1))
            self.assertIn("Wikilinks quebrados", report)
            self.assertIn("Inexistente", report)
            self.assertIn("Aliases duplicados", report)
            self.assertIn("Duplicado".casefold(), report.casefold())
            self.assertIn("pasta excluída", report)

    def test_output_inside_vault_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            vault = Path(directory) / "vault"
            vault.mkdir()
            with self.assertRaises(ReportError):
                _outside_vault(vault / "relatorio.md", vault)


if __name__ == "__main__":
    unittest.main()
