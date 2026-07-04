from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import re
from typing import Callable, Sequence
import unicodedata

from src.config import AppConfig


SUPPORTED_DISTANCE_METRIC = "l2"
RERANK_CANDIDATE_MULTIPLIER = 4
MAX_CONTEXT_CHARACTERS = 24_000
LORE_FORBIDDEN_DIRS = {
    "00 - modelos",
    "98 - links pendentes",
    "99 - relatórios do vault",
}
LORE_FORBIDDEN_TAGS = {"ignorar-rag", "link-pendente", "suporte-vault"}
QUESTION_WORDS = {
    "como",
    "explique",
    "o",
    "que",
    "qual",
    "quais",
    "quem",
    "quando",
    "onde",
    "porque",
    "porquê",
}
QUESTION_STARTERS = QUESTION_WORDS - {"a", "o"}
CONNECTORS = {"a", "as", "da", "das", "de", "do", "dos", "e", "o", "os"}
STOPWORDS = QUESTION_WORDS | CONNECTORS | {
    "com",
    "em",
    "entre",
    "essa",
    "esse",
    "esta",
    "este",
    "foi",
    "no",
    "na",
    "nas",
    "nos",
    "para",
    "pelo",
    "pela",
    "se",
    "são",
    "sua",
    "suas",
    "seu",
    "seus",
    "um",
    "uma",
}


class RetrievalError(RuntimeError):
    """Falha ao preparar ou executar a recuperação local."""


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    rank: int
    document: str
    path: str
    title: str
    chunk_index: int | str
    distance: float
    score: float
    relevant: bool
    profile: str
    evidence_id: str | None = None
    boost_reasons: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    wikilinks: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    chunk_id: str = ""
    sources: tuple[str, ...] = ()
    matched_subqueries: tuple[str, ...] = ()
    threshold_passed: bool = False
    auxiliary_kind: str | None = None
    context_included: bool = True

    @property
    def source_label(self) -> str:
        if len(self.sources) > 1:
            return "mixed"
        return self.sources[0] if self.sources else "vector"


@dataclass(frozen=True, slots=True)
class RetrievalAmbiguity:
    term: str
    paths: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    metric: str
    candidates: tuple[RetrievedChunk, ...]
    relevant_chunks: tuple[RetrievedChunk, ...]
    auxiliary_chunks: tuple[RetrievedChunk, ...] = ()
    subqueries: tuple[str, ...] = ()
    ambiguities: tuple[RetrievalAmbiguity, ...] = ()
    expansions: tuple[str, ...] = ()

    @property
    def context_chunks(self) -> tuple[RetrievedChunk, ...]:
        return (
            *self.relevant_chunks,
            *(chunk for chunk in self.auxiliary_chunks if chunk.context_included),
        )


@dataclass(frozen=True, slots=True)
class IndexedChunk:
    chunk_id: str
    document: str
    embedding: tuple[float, ...]
    path: str
    title: str
    chunk_index: int
    chunk_count: int
    aliases: tuple[str, ...]
    wikilinks: tuple[str, ...]
    tags: tuple[str, ...]


def json_text_list(value: object) -> tuple[str, ...]:
    if not isinstance(value, str) or not value:
        return ()
    try:
        loaded = json.loads(value)
    except json.JSONDecodeError:
        return ()
    if not isinstance(loaded, list):
        return ()
    return tuple(str(item).strip() for item in loaded if str(item).strip())


def normalize_phrase(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    without_marks = "".join(
        char for char in decomposed if not unicodedata.combining(char)
    )
    return " ".join(re.sub(r"[^a-z0-9]+", " ", without_marks).split())


def _meaningful_tokens(value: str) -> set[str]:
    return {
        token
        for token in normalize_phrase(value).split()
        if len(token) >= 3 and token not in STOPWORDS
    }


def mentioned(phrase: str, question: str) -> bool:
    normalized = normalize_phrase(phrase)
    return (
        len(normalized) >= 3
        and re.search(rf"\b{re.escape(normalized)}\b", question) is not None
    )


def lexical_boost(
    question: str,
    title: str,
    path: str,
    aliases: Sequence[str],
    wikilinks: Sequence[str],
) -> tuple[float, tuple[str, ...]]:
    normalized_question = normalize_phrase(question)
    reasons: list[str] = []
    boost = 0.0
    if mentioned(title, normalized_question) or mentioned(
        Path(path).stem, normalized_question
    ):
        boost += 0.20
        reasons.append("título/arquivo")
    title_norm = normalize_phrase(title)
    if any(
        normalize_phrase(alias) != title_norm
        and mentioned(alias, normalized_question)
        for alias in aliases
    ):
        boost += 0.15
        reasons.append("alias")
    if any(mentioned(link, normalized_question) for link in wikilinks):
        boost += 0.05
        reasons.append("wikilink")
    return min(boost, 0.30), tuple(reasons)


def parse_retrieval_results(
    results: dict,
    max_distance: float,
    metric: str = SUPPORTED_DISTANCE_METRIC,
    *,
    question: str = "",
    top_k: int | None = None,
    profile_name: str = "lore",
) -> RetrievalResult:
    """Compatibilidade para resultados de uma única consulta Chroma."""
    ids = (results.get("ids") or [[]])[0] or []
    documents = (results.get("documents") or [[]])[0] or []
    metadatas = (results.get("metadatas") or [[]])[0] or []
    distances = (results.get("distances") or [[]])[0] or []
    if not ids:
        ids = [""] * len(documents)
    raw_candidates: list[RetrievedChunk] = []
    for rank, (chunk_id, document, metadata, raw_distance) in enumerate(
        zip(ids, documents, metadatas, distances), start=1
    ):
        if not document or not isinstance(metadata, dict):
            continue
        try:
            distance = float(raw_distance)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(distance):
            continue
        path = str(metadata.get("path") or "nota desconhecida")
        aliases = json_text_list(metadata.get("aliases"))
        wikilinks = json_text_list(metadata.get("wikilinks"))
        tags = json_text_list(metadata.get("tags"))
        boost, reasons = lexical_boost(
            question,
            str(metadata.get("title") or "Sem título"),
            path,
            aliases,
            wikilinks,
        )
        passed = distance <= max_distance and not _blocked_by_profile(
            path, tags, profile_name
        )
        if distance <= max_distance and not passed:
            reasons = (*reasons, "bloqueado-perfil-lore")
        raw_candidates.append(
            RetrievedChunk(
                rank=rank,
                document=str(document),
                path=path,
                title=str(metadata.get("title") or "Sem título"),
                chunk_index=metadata.get("chunk_index", "?"),
                distance=distance,
                score=max(0.0, distance - boost),
                relevant=passed,
                threshold_passed=passed,
                profile=profile_name,
                boost_reasons=reasons,
                aliases=aliases,
                wikilinks=wikilinks,
                tags=tags,
                chunk_id=str(chunk_id),
                sources=("vector",),
                matched_subqueries=(question,) if question else (),
            )
        )
    ordered = sorted(
        raw_candidates,
        key=lambda item: (not item.threshold_passed, item.score, item.distance, item.rank),
    )
    selected_ids = {
        item.chunk_id or f"legacy:{index}"
        for index, item in enumerate(
            (item for item in ordered if item.threshold_passed), start=1
        )
        if top_k is None or index <= top_k
    }
    candidates: list[RetrievedChunk] = []
    relevant: list[RetrievedChunk] = []
    for rank, item in enumerate(ordered, start=1):
        identity = item.chunk_id or f"legacy:{rank}"
        is_selected = identity in selected_ids
        updated = replace(
            item,
            rank=rank,
            relevant=is_selected,
            evidence_id=f"E{len(relevant) + 1}" if is_selected else None,
        )
        candidates.append(updated)
        if is_selected:
            relevant.append(updated)
    return RetrievalResult(metric, tuple(candidates), tuple(relevant))


def squared_l2(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise RetrievalError("Embedding com dimensão incompatível no índice.")
    return sum((float(a) - float(b)) ** 2 for a, b in zip(left, right))


def _blocked_by_profile(path: str, tags: Sequence[str], profile_name: str) -> bool:
    if profile_name != "lore":
        return False
    top_dir = Path(path).parts[0].casefold() if Path(path).parts else ""
    normalized_tags = {tag.casefold().lstrip("#") for tag in tags}
    return top_dir in LORE_FORBIDDEN_DIRS or bool(
        normalized_tags & LORE_FORBIDDEN_TAGS
    )


def _capitalized_phrases(question: str) -> list[str]:
    capital = r"[A-ZÁÉÍÓÚÂÊÔÃÕÇ][\wÀ-ÿ'’-]*"
    connector = r"d[aeo]s?"
    pattern = re.compile(
        rf"\b(?:[OA]s?\s+)?{capital}(?:\s+(?:{connector}\s+)?{capital})*",
        flags=re.UNICODE,
    )
    phrases: list[str] = []
    for match in pattern.finditer(question):
        phrase = match.group(0).strip()
        first = normalize_phrase(phrase).split()[0]
        if first not in QUESTION_STARTERS:
            phrases.append(phrase)
    return phrases


class RetrievalEngine:
    def __init__(
        self,
        config: AppConfig,
        collection,
        metric: str,
        profile_name: str,
    ) -> None:
        if metric.casefold() != SUPPORTED_DISTANCE_METRIC:
            raise RetrievalError(f"Métrica não suportada: {metric}")
        self.config = config
        self.collection = collection
        self.metric = metric.casefold()
        self.profile_name = profile_name
        self.records = self._load_records()
        self.by_id = {record.chunk_id: record for record in self.records}
        self.by_path_index = {
            (record.path, record.chunk_index): record for record in self.records
        }
        self.records_by_path: dict[str, list[IndexedChunk]] = defaultdict(list)
        self.resolver: dict[str, set[str]] = defaultdict(set)
        self.entity_labels: dict[str, str] = {}
        self._build_catalog()

    def _load_records(self) -> tuple[IndexedChunk, ...]:
        try:
            raw = self.collection.get(
                include=["documents", "metadatas", "embeddings"]
            )
        except Exception as exc:
            raise RetrievalError(f"Falha ao carregar o índice para busca híbrida: {exc}") from exc
        records: list[IndexedChunk] = []
        ids = raw.get("ids") or []
        documents = raw.get("documents") or []
        metadatas = raw.get("metadatas") or []
        embeddings = raw.get("embeddings")
        if embeddings is None:
            raise RetrievalError("O índice não retornou embeddings para busca híbrida.")
        for chunk_id, document, metadata, embedding in zip(
            ids, documents, metadatas, embeddings
        ):
            if not document or not isinstance(metadata, dict) or embedding is None:
                continue
            try:
                chunk_index = int(metadata.get("chunk_index", 0))
                chunk_count = int(metadata.get("chunk_count", 1))
            except (TypeError, ValueError):
                continue
            records.append(
                IndexedChunk(
                    chunk_id=str(chunk_id),
                    document=str(document),
                    embedding=tuple(float(value) for value in embedding),
                    path=str(metadata.get("path") or "nota desconhecida"),
                    title=str(metadata.get("title") or "Sem título"),
                    chunk_index=chunk_index,
                    chunk_count=chunk_count,
                    aliases=json_text_list(metadata.get("aliases")),
                    wikilinks=json_text_list(metadata.get("wikilinks")),
                    tags=json_text_list(metadata.get("tags")),
                )
            )
        if not records:
            raise RetrievalError("Nenhum chunk utilizável foi carregado do índice.")
        return tuple(records)

    def _build_catalog(self) -> None:
        note_records: dict[str, IndexedChunk] = {}
        for record in self.records:
            self.records_by_path[record.path].append(record)
            note_records.setdefault(record.path, record)
        for path, records in self.records_by_path.items():
            records.sort(key=lambda item: item.chunk_index)
            note = note_records[path]
            path_without_suffix = str(Path(path).with_suffix(""))
            values = (
                note.title,
                Path(path).stem,
                path,
                path_without_suffix,
                *note.aliases,
            )
            for value in values:
                key = normalize_phrase(value)
                if key:
                    self.resolver[key].add(path)
                    self.entity_labels.setdefault(key, value)
            for link in note.wikilinks:
                key = normalize_phrase(link)
                if key:
                    self.entity_labels.setdefault(key, link)

    def decompose_question(self, question: str) -> tuple[str, ...]:
        normalized_question = normalize_phrase(question)
        found: list[tuple[int, int, str]] = []
        for key, label in self.entity_labels.items():
            match = re.search(rf"\b{re.escape(key)}\b", normalized_question)
            if match and key.split()[0] not in QUESTION_STARTERS:
                found.append((match.start(), match.end(), label))
        entities: list[str] = []
        seen: set[str] = set()
        occupied: list[tuple[int, int]] = []
        for start, end, label in sorted(
            found, key=lambda item: (item[0], -(item[1] - item[0]))
        ):
            if any(start >= left and end <= right for left, right in occupied):
                continue
            key = normalize_phrase(label)
            if key not in seen:
                seen.add(key)
                entities.append(label)
                occupied.append((start, end))
        for phrase in _capitalized_phrases(question):
            key = normalize_phrase(phrase)
            if key and key not in seen:
                seen.add(key)
                entities.append(phrase)
        queries = [question.strip()]
        queries.extend(entities)
        if not entities:
            path_anchor = self._path_anchor_query(question)
            if path_anchor:
                queries.append(path_anchor)
            original_words = re.findall(r"[\wÀ-ÿ'’-]+", question, flags=re.UNICODE)
            meaningful = [
                word
                for word in original_words
                if len(normalize_phrase(word)) >= 3
                and normalize_phrase(word) not in STOPWORDS
            ]
            if len(meaningful) >= 2:
                queries.append(" ".join(meaningful[:3]))
                queries.extend(
                    " ".join(meaningful[index : index + 2])
                    for index in range(len(meaningful) - 1)
                )
        for left_index, left in enumerate(entities):
            for right in entities[left_index + 1 :]:
                queries.append(f"{left} {right}")
        deduplicated: list[str] = []
        seen_queries: set[str] = set()
        for query in queries:
            key = normalize_phrase(query)
            if key and key not in seen_queries:
                seen_queries.add(key)
                deduplicated.append(query)
            if len(deduplicated) >= self.config.max_subqueries:
                break
        return tuple(deduplicated)

    def _path_anchor_query(self, question: str) -> str | None:
        tokens = _meaningful_tokens(question)
        if len(tokens) < 2:
            return None
        scored: list[tuple[int, str]] = []
        for path in self.records_by_path:
            overlap = len(tokens & _meaningful_tokens(path))
            if overlap >= 2:
                scored.append((overlap, path))
        if not scored:
            return None
        best_overlap = max(item[0] for item in scored)
        paths = [
            Path(path).parts[:-1]
            for overlap, path in scored
            if overlap == best_overlap
        ]
        if not paths:
            return None
        common: list[str] = []
        for parts in zip(*paths):
            if len(set(parts)) != 1:
                break
            common.append(parts[0])
        if len(common) < 2:
            return None
        anchor = "/".join(common)
        if len(tokens & _meaningful_tokens(anchor)) < 2:
            return None
        return f"CAMINHO: {anchor}"

    def _ambiguities(self, subqueries: Sequence[str]) -> tuple[RetrievalAmbiguity, ...]:
        result: list[RetrievalAmbiguity] = []
        seen: set[str] = set()
        for query in subqueries[1:]:
            key = normalize_phrase(query)
            paths = self.resolver.get(key, set())
            if len(paths) > 1 and key not in seen:
                seen.add(key)
                result.append(
                    RetrievalAmbiguity(query, tuple(sorted(paths, key=str.casefold)))
                )
        return tuple(result)

    def _text_score(
        self, record: IndexedChunk, subquery: str
    ) -> tuple[float, set[str]]:
        query = normalize_phrase(subquery)
        if not query:
            return 0.0, set()
        tokens = _meaningful_tokens(subquery)
        fields = {
            "title": (record.title, Path(record.path).stem),
            "alias": record.aliases,
            "wikilink": record.wikilinks,
            "text": (record.path, record.document),
        }
        exact_weights = {"title": 12.0, "alias": 10.0, "wikilink": 8.0, "text": 3.0}
        token_weights = {"title": 4.0, "alias": 3.0, "wikilink": 2.5, "text": 1.0}
        score = 0.0
        sources: set[str] = set()
        for source, values in fields.items():
            normalized_values = tuple(normalize_phrase(value) for value in values)
            if any(query == value or (len(query) >= 4 and query in value) for value in normalized_values):
                score += exact_weights[source]
                sources.add(source)
            if tokens:
                field_tokens = _meaningful_tokens(" ".join(values))
                overlap = len(tokens & field_tokens) / len(tokens)
                if overlap:
                    score += token_weights[source] * overlap
                    sources.add(source)
        return score, sources

    def _lexical_candidates(
        self, subqueries: Sequence[str], limit: int
    ) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
        origins: dict[str, set[str]] = defaultdict(set)
        matches: dict[str, set[str]] = defaultdict(set)
        if not self.config.hybrid_search:
            return origins, matches
        ranked: list[tuple[float, str, str, set[str]]] = []
        for subquery in subqueries:
            for record in self.records:
                score, sources = self._text_score(record, subquery)
                if score > 0:
                    ranked.append((score, record.chunk_id, subquery, sources))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        selected_ids: set[str] = set()
        for _score, chunk_id, subquery, sources in ranked:
            if chunk_id not in selected_ids and len(selected_ids) >= limit:
                continue
            selected_ids.add(chunk_id)
            origins[chunk_id].update(sources)
            matches[chunk_id].add(subquery)
        return origins, matches

    def _make_chunk(
        self,
        record: IndexedChunk,
        question: str,
        distance: float,
        sources: set[str],
        matches: set[str],
        *,
        auxiliary_kind: str | None = None,
    ) -> RetrievedChunk:
        boost, reasons = lexical_boost(
            question, record.title, record.path, record.aliases, record.wikilinks
        )
        passed = distance <= self.config.max_distance and not _blocked_by_profile(
            record.path, record.tags, self.profile_name
        )
        if distance <= self.config.max_distance and not passed:
            reasons = (*reasons, "bloqueado-perfil-lore")
        return RetrievedChunk(
            rank=0,
            document=record.document,
            path=record.path,
            title=record.title,
            chunk_index=record.chunk_index,
            distance=distance,
            score=max(0.0, distance - boost),
            relevant=False,
            threshold_passed=passed,
            profile=self.profile_name,
            boost_reasons=reasons,
            aliases=record.aliases,
            wikilinks=record.wikilinks,
            tags=record.tags,
            chunk_id=record.chunk_id,
            sources=tuple(sorted(sources)),
            matched_subqueries=tuple(sorted(query for query in matches if query)),
            auxiliary_kind=auxiliary_kind,
        )

    def _best_distance(
        self, record: IndexedChunk, embeddings: Sequence[Sequence[float]]
    ) -> float:
        return min(squared_l2(embedding, record.embedding) for embedding in embeddings)

    def _linked_records(
        self,
        primaries: Sequence[RetrievedChunk],
        embeddings: Sequence[Sequence[float]],
        ambiguous_keys: set[str],
        mentioned_keys: set[str],
    ) -> list[tuple[IndexedChunk, float, str]]:
        ranked: list[tuple[float, IndexedChunk, str]] = []
        seen_paths: set[str] = set()
        primary_paths = {chunk.path for chunk in primaries}
        for primary in primaries:
            record = self.by_id.get(primary.chunk_id)
            if record is None:
                continue
            for link in record.wikilinks:
                key = normalize_phrase(link)
                paths = self.resolver.get(key, set())
                if len(paths) != 1:
                    if len(paths) > 1 and key in mentioned_keys:
                        ambiguous_keys.add(key)
                    continue
                path = next(iter(paths))
                if path in primary_paths or path in seen_paths:
                    continue
                seen_paths.add(path)
                choices = self.records_by_path.get(path, [])
                if not choices:
                    continue
                best = min(
                    choices, key=lambda item: self._best_distance(item, embeddings)
                )
                ranked.append((self._best_distance(best, embeddings), best, link))
        ranked.sort(key=lambda item: (item[0], item[1].path.casefold()))
        return [(record, distance, link) for distance, record, link in ranked]

    def retrieve(
        self,
        question: str,
        embedder: Callable[[str, Sequence[str]], list[list[float]]],
    ) -> RetrievalResult:
        subqueries = self.decompose_question(question)
        embeddings = embedder(self.config.embedding_model, list(subqueries))
        if len(embeddings) != len(subqueries):
            raise RetrievalError("O Ollama retornou uma quantidade inesperada de embeddings.")
        candidate_limit = min(
            self.config.top_k * RERANK_CANDIDATE_MULTIPLIER, len(self.records)
        )
        try:
            vector_results = self.collection.query(
                query_embeddings=embeddings,
                n_results=candidate_limit,
                include=["distances"],
            )
        except Exception as exc:
            raise RetrievalError(f"Falha na busca vetorial: {exc}") from exc

        origins: dict[str, set[str]] = defaultdict(set)
        matches: dict[str, set[str]] = defaultdict(set)
        for subquery, ids in zip(subqueries, vector_results.get("ids") or []):
            for chunk_id in ids:
                origins[str(chunk_id)].add("vector")
                matches[str(chunk_id)].add(subquery)
        lexical_origins, lexical_matches = self._lexical_candidates(
            subqueries, candidate_limit
        )
        for chunk_id, values in lexical_origins.items():
            origins[chunk_id].update(values)
        for chunk_id, values in lexical_matches.items():
            matches[chunk_id].update(values)

        raw_candidates: list[RetrievedChunk] = []
        for chunk_id, sources in origins.items():
            record = self.by_id.get(chunk_id)
            if record is None:
                continue
            raw_candidates.append(
                self._make_chunk(
                    record,
                    question,
                    self._best_distance(record, embeddings),
                    sources,
                    matches[chunk_id],
                )
            )
        raw_candidates.sort(
            key=lambda item: (
                not item.threshold_passed,
                item.score,
                item.distance,
                item.path.casefold(),
                int(item.chunk_index),
            )
        )
        primaries = [
            replace(item, relevant=True)
            for item in raw_candidates
            if item.threshold_passed
        ][: self.config.top_k]

        ambiguities = list(self._ambiguities(subqueries))
        ambiguous_keys = {normalize_phrase(item.term) for item in ambiguities}
        mentioned_keys = {
            normalize_phrase(query) for query in subqueries[1:]
        }
        expansions: list[str] = []
        auxiliary: list[RetrievedChunk] = []
        primary_ids = {chunk.chunk_id for chunk in primaries}
        if self.config.wikilink_expansion and self.config.max_wikilink_expansions:
            linked = self._linked_records(
                primaries, embeddings, ambiguous_keys, mentioned_keys
            )
            for record, distance, link in linked[: self.config.max_wikilink_expansions]:
                expansions.append(f"{link} -> {record.path}")
                if record.chunk_id in primary_ids:
                    continue
                expanded = self._make_chunk(
                    record,
                    question,
                    distance,
                    {"wikilink"},
                    {link},
                    auxiliary_kind="wikilink",
                )
                if expanded.threshold_passed and len(primaries) < self.config.top_k:
                    promoted = replace(
                        expanded, relevant=True, auxiliary_kind=None
                    )
                    primaries.append(promoted)
                    primary_ids.add(promoted.chunk_id)
                else:
                    auxiliary.append(expanded)

        if self.config.parent_window:
            auxiliary_ids = {chunk.chunk_id for chunk in auxiliary}
            for primary in tuple(primaries):
                try:
                    index = int(primary.chunk_index)
                except (TypeError, ValueError):
                    continue
                for neighbor_index in range(
                    max(0, index - self.config.parent_window),
                    index + self.config.parent_window + 1,
                ):
                    if neighbor_index == index:
                        continue
                    record = self.by_path_index.get((primary.path, neighbor_index))
                    if (
                        record is None
                        or record.chunk_id in primary_ids
                        or record.chunk_id in auxiliary_ids
                    ):
                        continue
                    auxiliary_ids.add(record.chunk_id)
                    auxiliary.append(
                        self._make_chunk(
                            record,
                            question,
                            self._best_distance(record, embeddings),
                            {"parent"},
                            set(),
                            auxiliary_kind="parent",
                        )
                    )

        for key in sorted(ambiguous_keys):
            paths = self.resolver.get(key, set())
            if len(paths) > 1 and not any(
                normalize_phrase(item.term) == key for item in ambiguities
            ):
                ambiguities.append(
                    RetrievalAmbiguity(
                        self.entity_labels.get(key, key),
                        tuple(sorted(paths, key=str.casefold)),
                    )
                )

        primaries.sort(key=lambda item: (item.score, item.distance, item.path.casefold()))
        primaries = [
            replace(chunk, rank=rank, evidence_id=f"E{rank}")
            for rank, chunk in enumerate(primaries, start=1)
        ]
        selected_by_id = {chunk.chunk_id: chunk for chunk in primaries}
        candidate_map = {chunk.chunk_id: chunk for chunk in raw_candidates}
        candidate_map.update(selected_by_id)
        ordered_candidates = sorted(
            candidate_map.values(),
            key=lambda item: (
                item.chunk_id not in selected_by_id,
                not item.threshold_passed,
                item.score,
                item.distance,
            ),
        )[:candidate_limit]
        candidates = tuple(
            selected_by_id.get(chunk.chunk_id, replace(chunk, relevant=False, evidence_id=None))
            for chunk in ordered_candidates
        )

        used_characters = sum(len(chunk.document) for chunk in primaries)
        bounded_auxiliary: list[RetrievedChunk] = []
        auxiliary.sort(
            key=lambda item: (
                item.auxiliary_kind != "wikilink",
                item.distance,
                item.path.casefold(),
                int(item.chunk_index),
            )
        )
        for chunk in auxiliary:
            included = used_characters + len(chunk.document) <= MAX_CONTEXT_CHARACTERS
            bounded_auxiliary.append(replace(chunk, context_included=included))
            if included:
                used_characters += len(chunk.document)

        return RetrievalResult(
            metric=self.metric,
            candidates=candidates,
            relevant_chunks=tuple(primaries),
            auxiliary_chunks=tuple(bounded_auxiliary),
            subqueries=subqueries,
            ambiguities=tuple(ambiguities),
            expansions=tuple(expansions),
        )
