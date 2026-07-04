from __future__ import annotations

from dataclasses import dataclass, replace
import math
import os
from pathlib import Path
import re
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
WINDOWS_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/](.*)$")


class ConfigError(ValueError):
    """Erro de configuração que pode ser corrigido pelo usuário."""


@dataclass(frozen=True, slots=True)
class IndexProfile:
    name: str
    include_dirs: tuple[str, ...]
    exclude_dirs: tuple[str, ...]
    exclude_tags: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class AppConfig:
    vault_path: Path
    db_path: Path
    collection_name: str
    chat_model: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    max_distance: float
    min_relevant_chunks: int
    default_profile: str
    global_ignored_dirs: tuple[str, ...]
    profiles: dict[str, IndexProfile]
    hybrid_search: bool = True
    parent_window: int = 1
    wikilink_expansion: bool = True
    max_wikilink_expansions: int = 3
    max_subqueries: int = 8
    ui_host: str = "127.0.0.1"
    ui_port: int = 7860
    obsidian_vault_name: str | None = None

    def get_profile(self, name: str | None = None) -> IndexProfile:
        selected = name or self.default_profile
        try:
            return self.profiles[selected]
        except KeyError as exc:
            available = ", ".join(sorted(self.profiles))
            raise ConfigError(
                f"Perfil desconhecido '{selected}'. Perfis disponíveis: {available}"
            ) from exc

    def collection_for_profile(self, name: str | None = None) -> str:
        selected = self.get_profile(name).name
        return self.collection_name if selected == self.default_profile else f"{self.collection_name}_{selected}"


def is_wsl() -> bool:
    if os.environ.get("WSL_DISTRO_NAME"):
        return True

    try:
        release = Path("/proc/sys/kernel/osrelease").read_text(encoding="utf-8")
    except OSError:
        return False

    return "microsoft" in release.casefold()


def normalize_path(
    raw_path: str,
    base_dir: Path,
    *,
    running_in_wsl: bool | None = None,
) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ConfigError("O caminho configurado deve ser um texto não vazio.")

    value = raw_path.strip()
    match = WINDOWS_DRIVE_RE.match(value)

    if match:
        if running_in_wsl is None:
            running_in_wsl = is_wsl()
        if not running_in_wsl:
            raise ConfigError(
                f"Caminho Windows não pode ser convertido fora do WSL: {raw_path}"
            )

        drive, remainder = match.groups()
        remainder = remainder.replace("\\", "/").lstrip("/")
        path = Path("/mnt") / drive.casefold() / remainder
    else:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = base_dir / path

    return path.resolve(strict=False)


def _required_text(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"A opção '{key}' é obrigatória e deve ser um texto não vazio.")
    return value.strip()


def _integer(data: dict[str, Any], key: str, default: int | None = None) -> int:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"A opção '{key}' deve ser um número inteiro.")
    return value


def _number(data: dict[str, Any], key: str, default: float) -> float:
    value = data.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"A opção '{key}' deve ser um número.")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"A opção '{key}' deve ser um número finito.")
    return result


def _boolean(data: dict[str, Any], key: str, default: bool) -> bool:
    value = data.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(f"A opção '{key}' deve ser true ou false.")
    return value


def _optional_text(data: dict[str, Any], key: str) -> str | None:
    value = data.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"A opção '{key}' deve ser um texto não vazio ou null.")
    return value.strip()


def validate_retrieval_settings(
    *, top_k: int, max_distance: float, min_relevant_chunks: int
) -> None:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ConfigError("A opção 'top_k' deve ser um inteiro maior que zero.")
    if (
        isinstance(max_distance, bool)
        or not isinstance(max_distance, (int, float))
        or not math.isfinite(float(max_distance))
        or float(max_distance) < 0
    ):
        raise ConfigError(
            "A opção 'max_distance' deve ser um número finito maior ou igual a zero."
        )
    if (
        isinstance(min_relevant_chunks, bool)
        or not isinstance(min_relevant_chunks, int)
        or min_relevant_chunks < 1
        or min_relevant_chunks > top_k
    ):
        raise ConfigError(
            "A opção 'min_relevant_chunks' deve estar entre 1 e 'top_k'."
        )


def with_retrieval_overrides(
    config: AppConfig,
    *,
    top_k: int | None = None,
    max_distance: float | None = None,
    min_relevant_chunks: int | None = None,
) -> AppConfig:
    """Retorna uma cópia validada sem persistir ajustes no YAML."""
    values = {
        "top_k": config.top_k if top_k is None else top_k,
        "max_distance": config.max_distance if max_distance is None else max_distance,
        "min_relevant_chunks": (
            config.min_relevant_chunks
            if min_relevant_chunks is None
            else min_relevant_chunks
        ),
    }
    validate_retrieval_settings(**values)
    return replace(config, **values)


def _text_list(value: Any, label: str) -> tuple[str, ...]:
    if not isinstance(value, list) or any(
        not isinstance(item, str) or not item.strip() for item in value
    ):
        raise ConfigError(f"A opção '{label}' deve ser uma lista de textos.")
    return tuple(item.strip() for item in value)


def _load_profiles(data: dict[str, Any]) -> dict[str, IndexProfile]:
    raw_profiles = data.get("profiles")
    if not isinstance(raw_profiles, dict) or not raw_profiles:
        raise ConfigError("A opção 'profiles' deve definir ao menos um perfil.")

    profiles: dict[str, IndexProfile] = {}
    for name, raw in raw_profiles.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ConfigError(f"Nome de perfil inválido: {name!r}")
        if not isinstance(raw, dict):
            raise ConfigError(f"O perfil '{name}' deve ser um objeto YAML.")
        profiles[name] = IndexProfile(
            name=name,
            include_dirs=_text_list(raw.get("include_dirs", []), f"profiles.{name}.include_dirs"),
            exclude_dirs=_text_list(raw.get("exclude_dirs", []), f"profiles.{name}.exclude_dirs"),
            exclude_tags=tuple(
                tag.casefold().lstrip("#")
                for tag in _text_list(raw.get("exclude_tags", []), f"profiles.{name}.exclude_tags")
            ),
        )
    return profiles


def load_config(config_path: Path | str | None = None) -> AppConfig:
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    path = path.expanduser().resolve(strict=False)

    if not path.is_file():
        raise ConfigError(f"Arquivo de configuração não encontrado: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            loaded = yaml.safe_load(file)
    except (OSError, UnicodeError) as exc:
        raise ConfigError(f"Não foi possível ler {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML inválido em {path}: {exc}") from exc

    if not isinstance(loaded, dict):
        raise ConfigError(f"O arquivo {path} deve conter um objeto YAML.")

    chunk_size = _integer(loaded, "chunk_size")
    chunk_overlap = _integer(loaded, "chunk_overlap")
    top_k = _integer(loaded, "top_k")
    max_distance = _number(loaded, "max_distance", 1.20)
    min_relevant_chunks = _integer(loaded, "min_relevant_chunks", 2)
    hybrid_search = _boolean(loaded, "hybrid_search", True)
    parent_window = _integer(loaded, "parent_window", 1)
    wikilink_expansion = _boolean(loaded, "wikilink_expansion", True)
    max_wikilink_expansions = _integer(loaded, "max_wikilink_expansions", 3)
    max_subqueries = _integer(loaded, "max_subqueries", 8)

    if chunk_size <= 0:
        raise ConfigError("A opção 'chunk_size' deve ser maior que zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ConfigError(
            "A opção 'chunk_overlap' deve ser maior ou igual a zero e menor que 'chunk_size'."
        )
    validate_retrieval_settings(
        top_k=top_k,
        max_distance=max_distance,
        min_relevant_chunks=min_relevant_chunks,
    )
    if parent_window < 0 or parent_window > 3:
        raise ConfigError("A opção 'parent_window' deve estar entre 0 e 3.")
    if max_wikilink_expansions < 0:
        raise ConfigError(
            "A opção 'max_wikilink_expansions' deve ser maior ou igual a zero."
        )
    if max_subqueries < 1 or max_subqueries > 16:
        raise ConfigError("A opção 'max_subqueries' deve estar entre 1 e 16.")

    ui_host = loaded.get("ui_host", "127.0.0.1")
    if not isinstance(ui_host, str) or ui_host.strip() not in {
        "127.0.0.1",
        "localhost",
        "::1",
    }:
        raise ConfigError(
            "A opção 'ui_host' deve ser 127.0.0.1, localhost ou ::1; "
            "hosts públicos não são permitidos."
        )
    ui_host = ui_host.strip()
    ui_port = _integer(loaded, "ui_port", 7860)
    if ui_port < 1 or ui_port > 65535:
        raise ConfigError("A opção 'ui_port' deve estar entre 1 e 65535.")
    obsidian_vault_name = _optional_text(loaded, "obsidian_vault_name")

    profiles = _load_profiles(loaded)
    default_profile = _required_text(loaded, "default_profile")
    if default_profile not in profiles:
        raise ConfigError(f"O perfil padrão '{default_profile}' não existe em 'profiles'.")
    global_ignored_dirs = _text_list(
        loaded.get("global_ignored_dirs", []), "global_ignored_dirs"
    )

    db_path = loaded.get("db_path", "data/chroma")
    if not isinstance(db_path, str) or not db_path.strip():
        raise ConfigError("A opção 'db_path' deve ser um texto não vazio.")

    base_dir = path.parent
    return AppConfig(
        vault_path=normalize_path(_required_text(loaded, "vault_path"), base_dir),
        db_path=normalize_path(db_path, base_dir),
        collection_name=_required_text(loaded, "collection_name"),
        chat_model=_required_text(loaded, "chat_model"),
        embedding_model=_required_text(loaded, "embedding_model"),
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k,
        max_distance=max_distance,
        min_relevant_chunks=min_relevant_chunks,
        default_profile=default_profile,
        global_ignored_dirs=global_ignored_dirs,
        profiles=profiles,
        hybrid_search=hybrid_search,
        parent_window=parent_window,
        wikilink_expansion=wikilink_expansion,
        max_wikilink_expansions=max_wikilink_expansions,
        max_subqueries=max_subqueries,
        ui_host=ui_host,
        ui_port=ui_port,
        obsidian_vault_name=obsidian_vault_name,
    )


def validate_vault(vault_path: Path) -> None:
    if not vault_path.exists():
        raise ConfigError(
            f"Vault não encontrado: {vault_path}\n"
            "No WSL, use /mnt/c/... ou informe um caminho Windows como C:\\Users\\..."
        )
    if not vault_path.is_dir():
        raise ConfigError(f"O caminho do vault não é uma pasta: {vault_path}")
    if not os.access(vault_path, os.R_OK | os.X_OK):
        raise ConfigError(f"Sem permissão para ler o vault: {vault_path}")
