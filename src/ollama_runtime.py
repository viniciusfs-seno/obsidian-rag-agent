from __future__ import annotations

from collections.abc import Sequence

import ollama


class OllamaError(RuntimeError):
    """Falha acionável ao acessar o Ollama."""


def normalize_model_name(model: str) -> str:
    leaf = model.rsplit("/", 1)[-1]
    return model if ":" in leaf else f"{model}:latest"


def friendly_error(exc: Exception, model: str | None = None) -> OllamaError:
    if isinstance(exc, ConnectionError):
        return OllamaError(
            "Não foi possível conectar ao Ollama. Inicie-o com 'ollama serve' "
            "e tente novamente."
        )

    if isinstance(exc, ollama.ResponseError) and exc.status_code == 404 and model:
        return OllamaError(
            f"O modelo '{model}' não está instalado. Execute: ollama pull {model}"
        )

    detail = str(exc).strip() or type(exc).__name__
    return OllamaError(f"Falha ao acessar o Ollama: {detail}")


def ensure_models(models: Sequence[str]) -> None:
    unique_models = dict.fromkeys(models)
    for model in unique_models:
        try:
            ollama.show(model)
        except Exception as exc:
            raise friendly_error(exc, model) from exc


def embed_texts(model: str, texts: Sequence[str]) -> list[list[float]]:
    if not texts:
        return []

    try:
        response = ollama.embed(model=model, input=list(texts))
    except Exception as exc:
        raise friendly_error(exc, model) from exc

    embeddings = response.get("embeddings", [])
    if len(embeddings) != len(texts) or any(not embedding for embedding in embeddings):
        raise OllamaError(
            f"Ollama retornou embeddings inválidos para o modelo '{model}'."
        )

    return [list(embedding) for embedding in embeddings]
