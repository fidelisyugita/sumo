"""Local text embeddings for semantic search.

Two backends, tried in order:

1. ``fastembed``, when it is installed and importable.
2. A small built-in ONNX runner (huggingface_hub + tokenizers + onnxruntime).

The built-in one exists because ``fastembed`` depends on ``mmh3``, whose unsigned
native extension is blocked on Windows machines running Smart App Control. The
libraries the fallback uses ship signed binaries and load there.

If neither works, ``get_embedder()`` returns None and search falls back to
keyword-only - degraded, not broken.
"""

from __future__ import annotations

import threading
from typing import Sequence

import numpy as np

# ONNX exports that reliably carry tokenizer.json + onnx/model*.onnx.
# Multilingual first: meetings are often not in English.
ONNX_CANDIDATES = [
    "Xenova/multilingual-e5-small",
    "Xenova/paraphrase-multilingual-MiniLM-L12-v2",
    "Xenova/all-MiniLM-L6-v2",
]

ONNX_FILES = [
    "onnx/model_quantized.onnx",
    "onnx/model.onnx",
    "model.onnx",
]


class OnnxEmbedder:
    """Mean-pooled sentence embeddings from an ONNX encoder."""

    def __init__(self, repo: str, onnx_path: str, max_tokens: int = 384) -> None:
        import onnxruntime
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self.repo = repo
        self.max_tokens = max_tokens

        tok_file = hf_hub_download(repo_id=repo, filename="tokenizer.json")
        self.tokenizer = Tokenizer.from_file(tok_file)
        self.tokenizer.enable_truncation(max_length=max_tokens)
        self.tokenizer.enable_padding()

        model_file = hf_hub_download(repo_id=repo, filename=onnx_path)
        options = onnxruntime.SessionOptions()
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.intra_op_num_threads = 0  # let ORT pick
        self.session = onnxruntime.InferenceSession(
            model_file, sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {i.name for i in self.session.get_inputs()}

    @property
    def name(self) -> str:
        return self.repo

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        encodings = self.tokenizer.encode_batch(list(texts))
        ids = np.array([e.ids for e in encodings], dtype=np.int64)
        mask = np.array([e.attention_mask for e in encodings], dtype=np.int64)

        feed = {}
        if "input_ids" in self.input_names:
            feed["input_ids"] = ids
        if "attention_mask" in self.input_names:
            feed["attention_mask"] = mask
        if "token_type_ids" in self.input_names:
            feed["token_type_ids"] = np.zeros_like(ids)

        outputs = self.session.run(None, feed)
        hidden = outputs[0]  # (batch, tokens, dim)
        if hidden.ndim == 2:  # already pooled by the export
            vectors = hidden
        else:
            weights = mask[:, :, None].astype(np.float32)
            vectors = (hidden * weights).sum(axis=1) / np.clip(weights.sum(axis=1), 1e-9, None)

        vectors = vectors.astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms


class FastEmbedEmbedder:
    """Thin adapter so both backends look the same to the caller."""

    PREFERENCE = [
        "intfloat/multilingual-e5-small",
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "BAAI/bge-small-en-v1.5",
    ]

    def __init__(self, model_name: str = "") -> None:
        from fastembed import TextEmbedding

        supported = []
        for entry in TextEmbedding.list_supported_models():
            value = entry.get("model") if isinstance(entry, dict) else getattr(entry, "model", None)
            if value:
                supported.append(value)
        chosen = model_name if model_name in supported else ""
        if not chosen:
            chosen = next((m for m in self.PREFERENCE if m in supported), "")
        if not chosen and supported:
            chosen = supported[0]
        if not chosen:
            raise RuntimeError("fastembed reports no usable models")
        self._model = TextEmbedding(model_name=chosen)
        self.repo = chosen

    @property
    def name(self) -> str:
        return self.repo

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.asarray(list(self._model.embed(list(texts))), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms


_embedder = None
_tried = False
_lock = threading.Lock()
_reason = ""


def get_embedder(preferred: str = ""):
    """Load an embedder once. Returns None when semantic search is unavailable."""
    global _embedder, _tried, _reason
    if _tried:
        return _embedder
    with _lock:
        if _tried:
            return _embedder
        _tried = True
        errors = []

        try:
            _embedder = FastEmbedEmbedder(preferred)
            return _embedder
        except Exception as exc:
            errors.append(f"fastembed: {type(exc).__name__}: {exc}")

        repos = [preferred] if preferred else []
        repos += [r for r in ONNX_CANDIDATES if r != preferred]
        for repo in repos:
            for path in ONNX_FILES:
                try:
                    _embedder = OnnxEmbedder(repo, path)
                    return _embedder
                except Exception as exc:
                    errors.append(f"{repo}/{path}: {type(exc).__name__}")
        _reason = "; ".join(errors[:4])
        print(f"[sumo] semantic search unavailable, using keyword search only ({_reason})")
    return _embedder


def embedder_name() -> str:
    model = get_embedder()
    return model.name if model is not None else ""


def unavailable_reason() -> str:
    return _reason


def encode(texts: Sequence[str], kind: str = "passage") -> np.ndarray | None:
    """Embed texts. `kind` applies the query/passage prefix that e5 models expect."""
    model = get_embedder()
    if model is None or not texts:
        return None
    if "e5" in model.name.lower():
        prefix = "query: " if kind == "query" else "passage: "
        texts = [prefix + t for t in texts]
    return model.embed(list(texts))
