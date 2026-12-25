"""BAAI/bge-m3 dense embeddings via FastEmbed (ONNX Runtime).

PyTorch is blocked on this machine by Windows Application Control, so instead of
FlagEmbedding/sentence-transformers we run the official ONNX export from the
BAAI/bge-m3 Hugging Face repo (onnx/model.onnx + onnx/model.onnx_data, ~2.3 GB).
bge-m3 dense vectors = [CLS] token of the last hidden state, L2-normalised, 1024-dim.

The model is downloaded once into ./models (not the Windows Temp folder).
"""

from functools import lru_cache
from pathlib import Path

from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType

EMBED_MODEL = "BAAI/bge-m3"
DIM = 1024
MODELS_DIR = Path(__file__).parent / "models"

_registered = False


def _register() -> None:
    global _registered
    if _registered:
        return
    if EMBED_MODEL not in {m["model"] for m in TextEmbedding.list_supported_models()}:
        TextEmbedding.add_custom_model(
            model=EMBED_MODEL,
            pooling=PoolingType.CLS,
            normalization=True,
            sources=ModelSource(hf="BAAI/bge-m3"),
            dim=DIM,
            model_file="onnx/model.onnx",
            additional_files=["onnx/model.onnx_data", "onnx/Constant_7_attr__value"],
        )
    _registered = True


@lru_cache(maxsize=1)
def get_model() -> TextEmbedding:
    _register()
    return TextEmbedding(EMBED_MODEL, cache_dir=str(MODELS_DIR))


def embed_documents(texts: list[str], batch_size: int = 16) -> list[list[float]]:
    return [v.tolist() for v in get_model().embed(texts, batch_size=batch_size)]


def embed_query(text: str) -> list[float]:
    # bge-m3 needs no query instruction prefix (unlike bge-*-v1.5).
    return next(get_model().query_embed(text)).tolist()
