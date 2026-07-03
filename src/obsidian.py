from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
import json
import os
from pathlib import Path
import re
from typing import Any, Iterable

import yaml

from src.config import IndexProfile


WIKILINK_RE = re.compile(r"\[\[([^\]]+)\]\]")
TAG_RE = re.compile(r"(?<!\w)#([A-Za-zÀ-ÿ0-9_/-]+)")
MANDATORY_IGNORED_DIRS = frozenset(
    {".obsidian", ".git", ".trash", "node_modules", ".venv", "__pycache__"}
)
LIST_FIELDS = (
    "aliases",
    "tags",
    "faccoes",
    "locais",
    "relacionados",
    "personagens",
    "eventos",
)
INFERRED_TYPES = {
    "00 - modelos": "modelo",
    "01 - campanha": "campanha",
    "02 - mundo e história": "mundo-e-historia",
    "03 - organizações e facções": "organizacao-ou-faccao",
    "04 - personagens e npcs": "personagem-ou-npc",
    "05 - itens maldições e técnicas": "item-maldicao-ou-tecnica",
    "98 - links pendentes": "referencia-pendente",
    "99 - relatórios do vault": "relatorio-vault",
}


@dataclass(frozen=True, slots=True)
class ParsedNote:
    path: Path
    relative_path: str
    raw_text: str
    body: str
    title: str
    note_type: str
    type_source: str
    status: str
    aliases: tuple[str, ...]
    tags: tuple[str, ...]
    faccoes: tuple[str, ...]
    locais: tuple[str, ...]
    relacionados: tuple[str, ...]
    personagens: tuple[str, ...]
    eventos: tuple[str, ...]
    wikilinks: tuple[str, ...]
    frontmatter_present: bool
    frontmatter_error: str | None


@dataclass(frozen=True, slots=True)
class ProfileDecision:
    included: bool
    reasons: tuple[str, ...]


def effective_ignored_dirs(ignored_dirs: Iterable[str]) -> frozenset[str]:
    return frozenset(
        name.casefold() for name in (*MANDATORY_IGNORED_DIRS, *ignored_dirs)
    )


def should_ignore(path: Path, ignored_dirs: Iterable[str]) -> bool:
    ignored = effective_ignored_dirs(ignored_dirs)
    return any(part.casefold() in ignored for part in path.parts)


def iter_markdown_files(
    vault_path: Path, ignored_dirs: Iterable[str]
) -> Iterable[Path]:
    ignored = effective_ignored_dirs(ignored_dirs)
    if not vault_path.exists():
        raise FileNotFoundError(f"Vault não encontrado: {vault_path}")
    if not vault_path.is_dir():
        raise NotADirectoryError(f"O vault não é uma pasta: {vault_path}")

    for root, dirnames, filenames in os.walk(vault_path, topdown=True, followlinks=False):
        root_path = Path(root)
        dirnames[:] = sorted(
            (
                name
                for name in dirnames
                if name.casefold() not in ignored and not (root_path / name).is_symlink()
            ),
            key=str.casefold,
        )
        for filename in sorted(filenames, key=str.casefold):
            path = root_path / filename
            if path.suffix.casefold() == ".md" and path.is_file() and not path.is_symlink():
                yield path


def read_markdown(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def parse_frontmatter(text: str) -> tuple[dict[str, Any], str, bool, str | None]:
    if not text.startswith("---"):
        return {}, text, False, None
    lines = text.splitlines(keepends=True)
    closing = next(
        (index for index, line in enumerate(lines[1:], 1) if line.strip() in {"---", "..."}),
        None,
    )
    if closing is None:
        return {}, text, True, "frontmatter sem delimitador de fechamento"
    raw = "".join(lines[1:closing])
    try:
        loaded = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        return {}, "".join(lines[closing + 1 :]), True, str(exc).splitlines()[0]
    if loaded is None:
        loaded = {}
    if not isinstance(loaded, dict):
        return {}, "".join(lines[closing + 1 :]), True, "frontmatter não é um objeto YAML"
    return loaded, "".join(lines[closing + 1 :]), True, None


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value).strip()


def normalize_list(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    values = value if isinstance(value, list) else [value]
    result: list[str] = []
    for item in values:
        text = _text(item)
        if text and text not in result:
            result.append(text)
    return tuple(result)


def extract_title(path: Path, text: str) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# "):
            return stripped[2:].strip()
    return path.stem


def extract_wikilinks(text: str) -> list[str]:
    links: set[str] = set()
    for match in WIKILINK_RE.findall(text):
        clean = match.split("|")[0].split("#")[0].strip()
        if clean:
            links.add(clean)
    return sorted(links, key=str.casefold)


def extract_tags(text: str) -> list[str]:
    return sorted(set(TAG_RE.findall(text)), key=str.casefold)


def infer_type(relative_path: str) -> str:
    top = Path(relative_path).parts[0].casefold()
    return INFERRED_TYPES.get(top, "conteudo-vault")


def parse_note(path: Path, vault_path: Path) -> ParsedNote:
    raw = read_markdown(path)
    data, body, present, error = parse_frontmatter(raw)
    relative = path.relative_to(vault_path).as_posix()
    frontmatter_tags = normalize_list(data.get("tags"))
    inline_tags = tuple(extract_tags(body))
    tags = tuple(dict.fromkeys((*frontmatter_tags, *inline_tags)))
    explicit_type = _text(data.get("type"))
    values = {field: normalize_list(data.get(field)) for field in LIST_FIELDS}
    return ParsedNote(
        path=path,
        relative_path=relative,
        raw_text=raw,
        body=body,
        title=extract_title(path, body),
        note_type=explicit_type or infer_type(relative),
        type_source="frontmatter" if explicit_type else "inferred-folder",
        status=_text(data.get("status")),
        aliases=values["aliases"],
        tags=tags,
        faccoes=values["faccoes"],
        locais=values["locais"],
        relacionados=values["relacionados"],
        personagens=values["personagens"],
        eventos=values["eventos"],
        wikilinks=tuple(extract_wikilinks(raw)),
        frontmatter_present=present,
        frontmatter_error=error,
    )


def evaluate_profile(note: ParsedNote, profile: IndexProfile) -> ProfileDecision:
    parts = tuple(part.casefold() for part in Path(note.relative_path).parts)
    top = parts[0] if parts else ""
    include = {item.casefold() for item in profile.include_dirs}
    excluded_dirs = {item.casefold() for item in profile.exclude_dirs}
    excluded_tags = {item.casefold().lstrip("#") for item in profile.exclude_tags}
    note_tags = {tag.casefold().lstrip("#") for tag in note.tags}
    reasons: list[str] = []
    if note.frontmatter_error:
        reasons.append(f"frontmatter inválido: {note.frontmatter_error}")
    if include and top not in include:
        reasons.append("pasta fora do perfil")
    matched_dirs = sorted(set(parts) & excluded_dirs)
    reasons.extend(f"pasta excluída: {name}" for name in matched_dirs)
    matched_tags = sorted(note_tags & excluded_tags)
    reasons.extend(f"tag excluída: {tag}" for tag in matched_tags)
    return ProfileDecision(included=not reasons, reasons=tuple(reasons))


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size deve ser maior que zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap deve estar entre zero e chunk_size - 1.")
    text = text.strip()
    if not text:
        return []
    paragraphs = re.split(r"\n\s*\n", text)
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        if len(current) + len(paragraph) + 2 <= chunk_size:
            current = f"{current}\n\n{paragraph}".strip()
            continue
        if current:
            chunks.append(current)
        if len(paragraph) <= chunk_size:
            current = paragraph
            continue
        start = 0
        while start < len(paragraph):
            end = min(start + chunk_size, len(paragraph))
            chunks.append(paragraph[start:end])
            if end == len(paragraph):
                break
            start = end - overlap
        current = ""
    if current:
        chunks.append(current)
    return chunks


def build_chunk_metadata(
    note: ParsedNote,
    chunk_index: int,
    chunk_count: int,
    profile_name: str,
) -> dict[str, str | int | bool]:
    metadata: dict[str, str | int | bool] = {
        "path": note.relative_path,
        "title": " ".join(note.title.split()) or note.path.stem,
        "chunk_index": chunk_index,
        "chunk_count": chunk_count,
        "profile": profile_name,
        "type": note.note_type,
        "type_source": note.type_source,
        "status": note.status,
        "frontmatter_present": note.frontmatter_present,
    }
    for field in (*LIST_FIELDS, "wikilinks"):
        metadata[field] = json.dumps(getattr(note, field), ensure_ascii=False)
    return metadata
