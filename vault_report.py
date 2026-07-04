from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import re
import sys
import unicodedata

from rich.console import Console

from src.config import AppConfig, ConfigError, PROJECT_ROOT, load_config, validate_vault
from src.obsidian import evaluate_profile, iter_markdown_files, parse_note, should_ignore


console = Console()
LARGE_NOTE_CHARS = 10_000


class ReportError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class ReportStats:
    total_notes: int
    included_notes: int
    excluded_notes: int
    output_path: Path


def _normalize(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    plain = "".join(char for char in decomposed if not unicodedata.combining(char))
    return " ".join(re.sub(r"[^a-z0-9/]+", " ", plain).split())


def _table(counter: Counter[str], first: str) -> list[str]:
    lines = [f"| {first} | Total |", "| --- | ---: |"]
    lines.extend(f"| {key} | {value} |" for key, value in sorted(counter.items()))
    return lines


def _list_section(title: str, items: list[str], empty: str = "Nenhum.") -> list[str]:
    lines = [f"## {title}", ""]
    lines.extend(f"- {item}" for item in items) if items else lines.append(empty)
    lines.append("")
    return lines


def build_report(config, profile_name: str) -> tuple[str, int, int]:
    profile = config.get_profile(profile_name)
    notes = [
        parse_note(path, config.vault_path)
        for path in iter_markdown_files(config.vault_path, config.global_ignored_dirs)
    ]
    decisions = {note.relative_path: evaluate_profile(note, profile) for note in notes}

    folder_counts: Counter[str] = Counter()
    type_counts: Counter[str] = Counter()
    no_frontmatter: list[str] = []
    no_tags: list[str] = []
    parse_errors: list[str] = []
    large_notes: list[str] = []
    exclusions: list[str] = []
    titles: defaultdict[str, list[str]] = defaultdict(list)
    aliases: defaultdict[str, list[str]] = defaultdict(list)
    lookup: defaultdict[str, set[str]] = defaultdict(set)

    for target in config.vault_path.rglob("*"):
        if not target.is_file():
            continue
        relative = target.relative_to(config.vault_path)
        if should_ignore(relative, config.global_ignored_dirs):
            continue
        relative_text = relative.as_posix()
        for value in (
            relative_text,
            str(relative.with_suffix("")),
            target.name,
            target.stem,
        ):
            key = _normalize(value)
            if key:
                lookup[key].add(relative_text)

    for note in notes:
        raw_parent = str(Path(note.relative_path).parent)
        parent = "Raiz" if raw_parent == "." else raw_parent
        folder_counts[parent] += 1
        type_counts[note.note_type] += 1
        if not note.frontmatter_present:
            no_frontmatter.append(note.relative_path)
        if not note.tags:
            no_tags.append(note.relative_path)
        if note.frontmatter_error:
            parse_errors.append(f"`{note.relative_path}` — {note.frontmatter_error}")
        if len(note.raw_text) >= LARGE_NOTE_CHARS:
            large_notes.append(f"`{note.relative_path}` — {len(note.raw_text)} caracteres")
        decision = decisions[note.relative_path]
        if not decision.included:
            exclusions.append(f"`{note.relative_path}` — {'; '.join(decision.reasons)}")

        title_key = _normalize(note.title)
        titles[title_key].append(note.relative_path)
        relative_no_suffix = str(Path(note.relative_path).with_suffix(""))
        for key in {title_key, _normalize(note.path.stem), _normalize(relative_no_suffix)}:
            if key:
                lookup[key].add(note.relative_path)
        for alias in note.aliases:
            key = _normalize(alias)
            if key:
                aliases[key].append(note.relative_path)
                lookup[key].add(note.relative_path)

    broken: list[str] = []
    ambiguous: list[str] = []
    incoming: Counter[str] = Counter()
    outgoing: Counter[str] = Counter()
    for note in notes:
        for target in note.wikilinks:
            key = _normalize(target.removesuffix(".md"))
            matches = lookup.get(key, set())
            if not matches:
                broken.append(f"`{note.relative_path}` → `[[{target}]]`")
            elif len(matches) > 1:
                ambiguous.append(
                    f"`{note.relative_path}` → `[[{target}]]` ({len(matches)} destinos)"
                )
            else:
                destination = next(iter(matches))
                outgoing[note.relative_path] += 1
                incoming[destination] += 1

    duplicate_titles = [
        f"**{key}** — " + ", ".join(f"`{path}`" for path in paths)
        for key, paths in sorted(titles.items())
        if key and len(paths) > 1
    ]
    duplicate_aliases = [
        f"**{key}** — " + ", ".join(f"`{path}`" for path in sorted(set(paths)))
        for key, paths in sorted(aliases.items())
        if key and len(set(paths)) > 1
    ]
    orphans = [
        note.relative_path
        for note in notes
        if incoming[note.relative_path] == 0 and outgoing[note.relative_path] == 0
    ]
    included = sum(decision.included for decision in decisions.values())

    lines = [
        "# Relatório do Vault Obsidian",
        "",
        f"- Perfil avaliado: `{profile.name}`",
        f"- Total de notas analisadas: **{len(notes)}**",
        f"- Incluídas pelo perfil: **{included}**",
        f"- Excluídas pelo perfil: **{len(notes) - included}**",
        f"- Limite de nota grande: **{LARGE_NOTE_CHARS} caracteres**",
        "",
        "## Totais por pasta",
        "",
        *_table(folder_counts, "Pasta"),
        "",
        "## Totais por type",
        "",
        *_table(type_counts, "Type"),
        "",
    ]
    lines += _list_section("Notas sem frontmatter", [f"`{x}`" for x in no_frontmatter])
    lines += _list_section("Notas sem tags", [f"`{x}`" for x in no_tags])
    lines += _list_section("Frontmatter inválido", parse_errors)
    lines += _list_section("Wikilinks quebrados", broken)
    lines += _list_section("Wikilinks ambíguos", ambiguous)
    lines += _list_section("Aliases duplicados entre notas", duplicate_aliases)
    lines += _list_section("Títulos duplicados", duplicate_titles)
    lines += _list_section("Notas órfãs", [f"`{x}`" for x in orphans])
    lines += _list_section("Notas grandes", large_notes)
    lines += _list_section("Arquivos excluídos do perfil e motivo", exclusions)
    return "\n".join(lines).rstrip() + "\n", included, len(notes) - included


def _outside_vault(output: Path, vault: Path) -> None:
    try:
        output.resolve(strict=False).relative_to(vault.resolve(strict=False))
    except ValueError:
        return
    raise ReportError("O relatório deve ser salvo fora do vault.")


def run(
    profile_name: str | None = None,
    output: str | None = None,
    *,
    config: AppConfig | None = None,
) -> ReportStats:
    config = config or load_config()
    validate_vault(config.vault_path)
    profile = config.get_profile(profile_name)
    output_path = (
        Path(output).expanduser().resolve(strict=False)
        if output
        else PROJECT_ROOT / "reports" / f"vault_report_{profile.name}.md"
    )
    _outside_vault(output_path, config.vault_path)
    report, included, excluded = build_report(config, profile.name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    return ReportStats(included + excluded, included, excluded, output_path)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gera relatório somente leitura do vault.")
    parser.add_argument("--profile", help="perfil avaliado; padrão: default_profile")
    parser.add_argument("--output", help="arquivo de saída fora do vault")
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        arguments = create_parser().parse_args(argv)
        stats = run(arguments.profile, arguments.output)
    except KeyboardInterrupt:
        console.print("\n[yellow]Relatório interrompido.[/yellow]")
        return 130
    except (ConfigError, ReportError, OSError, UnicodeError) as exc:
        console.print(f"[red]Erro:[/red] {exc}")
        return 2
    console.print(f"[green]Relatório salvo:[/green] {stats.output_path}")
    console.print(f"Notas analisadas: {stats.total_notes}")
    console.print(f"Incluídas: {stats.included_notes}")
    console.print(f"Excluídas: {stats.excluded_notes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
