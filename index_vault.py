from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Callable, Sequence
from uuid import uuid4

import chromadb
from rich.console import Console
from rich.progress import track

from src.config import AppConfig, ConfigError, load_config, validate_vault
from src.obsidian import (
    build_chunk_metadata,
    chunk_text,
    evaluate_profile,
    iter_markdown_files,
    parse_note,
)
from src.ollama_runtime import (
    OllamaError,
    embed_texts,
    ensure_models,
    normalize_model_name,
)


console = Console()
EMBEDDING_BATCH_SIZE = 16
INDEX_SCHEMA_VERSION = 2


class IndexingError(RuntimeError):
    """Falha que impede criar um índice completo e confiável."""


@dataclass(frozen=True, slots=True)
class IndexStats:
    files_found: int
    files_eligible: int
    files_indexed: int
    empty_files: int
    excluded_files: int
    chunks: int


def stable_id(relative_path: str, chunk_index: int, chunk: str) -> str:
    raw = f"{relative_path}:{chunk_index}:{chunk}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _collection_names(client: chromadb.ClientAPI) -> set[str]:
    return {collection.name for collection in client.list_collections()}


def _delete_if_exists(client: chromadb.ClientAPI, name: str) -> None:
    if name in _collection_names(client):
        client.delete_collection(name)


def _swap_collections(
    client: chromadb.ClientAPI,
    staging_name: str,
    active_name: str,
) -> None:
    names = _collection_names(client)
    staging = client.get_collection(staging_name)

    if active_name not in names:
        staging.modify(name=active_name)
        return

    backup_name = f"backup_{uuid4().hex}"
    active = client.get_collection(active_name)
    active.modify(name=backup_name)

    try:
        staging.modify(name=active_name)
    except Exception as swap_error:
        try:
            client.get_collection(backup_name).modify(name=active_name)
        except Exception as rollback_error:
            raise IndexingError(
                "Falha ao ativar o novo índice e também ao restaurar o anterior. "
                f"Coleção de recuperação: {backup_name}. Erro: {rollback_error}"
            ) from swap_error
        raise IndexingError(
            "Falha ao ativar o novo índice; o índice anterior foi restaurado."
        ) from swap_error

    try:
        client.delete_collection(backup_name)
    except Exception as exc:
        console.print(
            "[yellow]Aviso:[/yellow] o novo índice está ativo, mas a coleção de "
            f"backup '{backup_name}' não pôde ser removida: {exc}"
        )


def rebuild_index(
    config: AppConfig,
    *,
    profile_name: str | None = None,
    client: chromadb.ClientAPI | None = None,
    embedder: Callable[[str, Sequence[str]], list[list[float]]] = embed_texts,
    show_progress: bool = True,
) -> IndexStats:
    profile = config.get_profile(profile_name)
    collection_name = config.collection_for_profile(profile.name)
    files = list(iter_markdown_files(config.vault_path, config.global_ignored_dirs))
    if not files:
        raise IndexingError(f"Nenhum arquivo Markdown encontrado em {config.vault_path}.")

    if client is None:
        try:
            config.db_path.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(config.db_path))
        except Exception as exc:
            raise IndexingError(
                f"Não foi possível abrir o banco vetorial em {config.db_path}: {exc}"
            ) from exc

    staging_name = f"staging_{uuid4().hex}"
    collection = None
    swapped = False

    try:
        collection = client.create_collection(
            name=staging_name,
            metadata={
                "schema_version": INDEX_SCHEMA_VERSION,
                "embedding_model": normalize_model_name(config.embedding_model),
                "distance_metric": "l2",
                "profile": profile.name,
                "chunk_size": config.chunk_size,
                "chunk_overlap": config.chunk_overlap,
            },
            configuration={"hnsw": {"space": "l2"}},
        )

        batch_ids: list[str] = []
        batch_documents: list[str] = []
        batch_embedding_inputs: list[str] = []
        batch_metadatas: list[dict[str, str | int]] = []
        files_indexed = 0
        files_eligible = 0
        empty_files = 0
        excluded_files = 0
        total_chunks = 0

        def flush_batch() -> None:
            nonlocal total_chunks
            if not batch_documents:
                return

            try:
                embeddings = embedder(config.embedding_model, batch_embedding_inputs)
                collection.upsert(
                    ids=batch_ids,
                    documents=batch_documents,
                    embeddings=embeddings,
                    metadatas=batch_metadatas,
                )
            except OllamaError:
                raise
            except Exception as exc:
                first_source = batch_metadatas[0]["path"]
                raise IndexingError(
                    f"Falha ao gravar o lote iniciado em '{first_source}': {exc}"
                ) from exc

            total_chunks += len(batch_documents)
            batch_ids.clear()
            batch_documents.clear()
            batch_embedding_inputs.clear()
            batch_metadatas.clear()

        iterable = track(files, description="Indexando notas...") if show_progress else files
        for path in iterable:
            try:
                note = parse_note(path, config.vault_path)
            except (OSError, UnicodeError) as exc:
                relative = path.relative_to(config.vault_path).as_posix()
                raise IndexingError(
                    f"Não foi possível ler a nota '{relative}' como UTF-8: {exc}"
                ) from exc

            decision = evaluate_profile(note, profile)
            if not decision.included:
                excluded_files += 1
                continue
            files_eligible += 1

            if not note.body.strip():
                empty_files += 1
                continue

            chunks = chunk_text(
                note.body,
                chunk_size=config.chunk_size,
                overlap=config.chunk_overlap,
            )
            if not chunks:
                empty_files += 1
                continue

            relative_path = note.relative_path

            for chunk_index, chunk in enumerate(chunks):
                batch_ids.append(stable_id(relative_path, chunk_index, chunk))
                batch_documents.append(chunk)
                semantic_header = [
                    f"TÍTULO: {note.title}",
                    f"CAMINHO: {relative_path}",
                    f"TYPE: {note.note_type}",
                ]
                if note.aliases:
                    semantic_header.append(f"ALIASES: {', '.join(note.aliases)}")
                if note.tags:
                    semantic_header.append(f"TAGS: {', '.join(note.tags[:20])}")
                if note.wikilinks:
                    semantic_header.append(
                        f"WIKILINKS: {', '.join(note.wikilinks[:20])}"
                    )
                batch_embedding_inputs.append("\n".join((*semantic_header, "", chunk)))
                batch_metadatas.append(
                    build_chunk_metadata(
                        note=note,
                        chunk_index=chunk_index,
                        chunk_count=len(chunks),
                        profile_name=profile.name,
                    )
                )
                if len(batch_documents) >= EMBEDDING_BATCH_SIZE:
                    flush_batch()

            files_indexed += 1

        flush_batch()

        if total_chunks == 0 or collection.count() == 0:
            raise IndexingError(
                "Nenhum trecho com conteúdo foi gerado; o índice anterior foi preservado."
            )

        _swap_collections(client, staging_name, collection_name)
        swapped = True
        return IndexStats(
            files_found=len(files),
            files_eligible=files_eligible,
            files_indexed=files_indexed,
            empty_files=empty_files,
            excluded_files=excluded_files,
            chunks=total_chunks,
        )
    finally:
        if collection is not None and not swapped:
            try:
                _delete_if_exists(client, staging_name)
            except Exception:
                pass


def run(profile_name: str | None = None) -> IndexStats:
    config = load_config()
    validate_vault(config.vault_path)
    profile = config.get_profile(profile_name)
    ensure_models([config.embedding_model])

    console.print(f"[bold]Vault:[/bold] {config.vault_path}")
    console.print(f"[bold]Banco vetorial:[/bold] {config.db_path}")
    console.print(f"[bold]Modelo de embeddings:[/bold] {config.embedding_model}")
    console.print(f"[bold]Perfil:[/bold] {profile.name}")
    console.print(f"[bold]Coleção:[/bold] {config.collection_for_profile(profile.name)}")
    return rebuild_index(config, profile_name=profile.name)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Indexa um perfil do vault Obsidian.")
    parser.add_argument("--profile", help="perfil configurado; padrão: default_profile")
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        arguments = create_parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code)
    try:
        stats = run(arguments.profile)
    except KeyboardInterrupt:
        console.print("\n[yellow]Indexação interrompida; o índice anterior foi preservado.[/yellow]")
        return 130
    except (ConfigError, OllamaError, IndexingError) as exc:
        console.print(f"[red]Erro:[/red] {exc}")
        return 2
    except Exception as exc:
        console.print(f"[red]Erro inesperado durante a indexação:[/red] {exc}")
        return 1

    console.print("[green]Indexação concluída.[/green]")
    console.print(f"Arquivos encontrados: {stats.files_found}")
    console.print(f"Arquivos elegíveis: {stats.files_eligible}")
    console.print(f"Arquivos indexados: {stats.files_indexed}")
    console.print(f"Arquivos vazios ignorados: {stats.empty_files}")
    console.print(f"Arquivos excluídos pelo perfil: {stats.excluded_files}")
    console.print(f"Trechos indexados: {stats.chunks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
