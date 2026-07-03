import unittest
from unittest.mock import patch

import ollama

from src.ollama_runtime import OllamaError, ensure_models


class OllamaRuntimeTests(unittest.TestCase):
    @patch("src.ollama_runtime.ollama.show", side_effect=ConnectionError("offline"))
    def test_offline_message_suggests_serve(self, _show) -> None:
        with self.assertRaisesRegex(OllamaError, "ollama serve"):
            ensure_models(["modelo"])

    @patch(
        "src.ollama_runtime.ollama.show",
        side_effect=ollama.ResponseError("not found", 404),
    )
    def test_missing_model_message_suggests_pull(self, _show) -> None:
        with self.assertRaisesRegex(OllamaError, "ollama pull modelo"):
            ensure_models(["modelo"])


if __name__ == "__main__":
    unittest.main()
