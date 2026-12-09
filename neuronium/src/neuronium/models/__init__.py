"""Models: provider-neutral types, offline stand-ins, live adapters, routing and embeddings."""
from .base import Message, Model, ModelError, ModelRequest, ModelResponse, ToolCall, ToolSpec, Usage
from .embed import HashingEmbedder, OpenAICompatEmbedder, build_embedder, cosine
from .offline import EchoModel, ScriptedModel
from .router import Router, build_model, role_of

__all__ = ["Message", "Model", "ModelError", "ModelRequest", "ModelResponse", "ToolCall", "ToolSpec", "Usage",
           "HashingEmbedder", "OpenAICompatEmbedder", "build_embedder", "cosine", "EchoModel", "ScriptedModel",
           "Router", "build_model", "role_of"]
