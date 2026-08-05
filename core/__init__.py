"""Transport-agnostic core of Allu AI: pipeline, observability, cache, guardrails.

Exports are lazy: importing `core.guardrails` or `core.observability` must not
drag in torch and the embedding models, so tests and CI stay fast.
"""

__all__ = ["RAGPipeline", "RAGResult", "get_pipeline"]


def __getattr__(name):
    if name in __all__:
        from core import pipeline

        return getattr(pipeline, name)
    raise AttributeError(f"module 'core' has no attribute {name!r}")
