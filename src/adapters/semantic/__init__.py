"""Optional CPU INT8 ONNX bilingual dual-head semantic STT router (Layer 1)."""

from adapters.semantic.async_worker import AsyncSemanticWorker, try_load_semantic_worker
from adapters.semantic.config import (
    SemanticRouterConfig,
    default_semantic_config,
    format_semantic_config,
    parse_semantic_config,
)
from adapters.semantic.onnx_predictor import OnnxSemanticPredictor, SemanticModelUnavailable

__all__ = [
    "AsyncSemanticWorker",
    "OnnxSemanticPredictor",
    "SemanticModelUnavailable",
    "SemanticRouterConfig",
    "default_semantic_config",
    "format_semantic_config",
    "parse_semantic_config",
    "try_load_semantic_worker",
]
