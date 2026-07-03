import json
from pathlib import Path
import tempfile
import unittest

from src.config import IndexProfile
from src.obsidian import (
    build_chunk_metadata,
    chunk_text,
    evaluate_profile,
    iter_markdown_files,
    parse_note,
)


class ObsidianTests(unittest.TestCase):
    def test_mandatory_custom_and_symlink_directories_are_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as external:
            vault = Path(directory)
            (vault / "nota.MD").write_text("ok", encoding="utf-8")
            for name in (".obsidian", ".git", "Archive"):
                folder = vault / name
                folder.mkdir()
                (folder / "ignorada.md").write_text("não", encoding="utf-8")
            external_note = Path(external) / "externa.md"
            external_note.write_text("não", encoding="utf-8")
            (vault / "atalho").symlink_to(Path(external), target_is_directory=True)

            files = list(iter_markdown_files(vault, ["Archive"]))
            self.assertEqual(files, [vault / "nota.MD"])

    def test_chunking_validates_limits_and_does_not_emit_overlap_tail(self) -> None:
        with self.assertRaises(ValueError):
            chunk_text("texto", 0, 0)
        with self.assertRaises(ValueError):
            chunk_text("texto", 10, 10)

        self.assertEqual(chunk_text("abcdefghijklmno", 10, 3), ["abcdefghij", "hijklmno"])

    def test_metadata_is_relative_posix_and_json_round_trips(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            vault = Path(directory)
            path = vault / "01 - Campanha" / "Nota.md"
            path.parent.mkdir()
            path.write_text(
                "---\ntags: [rpg, ação]\naliases: [Nome Alternativo]\nstatus: ativo\n---\n"
                "# Meu título\n\nTexto com [[Nota, com vírgula]].",
                encoding="utf-8",
            )
            note = parse_note(path, vault)
            metadata = build_chunk_metadata(note, 1, 2, "lore")

        self.assertEqual(metadata["path"], "01 - Campanha/Nota.md")
        self.assertEqual(metadata["title"], "Meu título")
        self.assertEqual(json.loads(metadata["wikilinks"]), ["Nota, com vírgula"])
        self.assertEqual(json.loads(metadata["tags"]), ["rpg", "ação"])
        self.assertEqual(json.loads(metadata["aliases"]), ["Nome Alternativo"])
        self.assertEqual(metadata["type"], "campanha")
        self.assertEqual(metadata["type_source"], "inferred-folder")

    def test_lore_excludes_support_folders_and_ignored_tag(self) -> None:
        profile = IndexProfile(
            "lore",
            ("01 - Campanha",),
            ("98 - Links Pendentes", "99 - Relatórios do Vault"),
            ("ignorar-rag",),
        )
        with tempfile.TemporaryDirectory() as directory:
            vault = Path(directory)
            cases = (
                ("98 - Links Pendentes/Pendente.md", "---\ntags: []\n---\n# Pendente"),
                ("99 - Relatórios do Vault/Relatório.md", "# Relatório"),
                ("01 - Campanha/Ignorada.md", "---\ntags: [ignorar-rag]\n---\n# Ignorada"),
            )
            for relative, content in cases:
                path = vault / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding="utf-8")
                self.assertFalse(evaluate_profile(parse_note(path, vault), profile).included)


if __name__ == "__main__":
    unittest.main()
