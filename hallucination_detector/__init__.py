"""Evidence-aware LLM hallucination detector."""
from .core import analyze_offline, split_claims, split_sources

__all__ = ["analyze_offline", "split_claims", "split_sources"]
