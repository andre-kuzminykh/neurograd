"""Neurograd — an open-source engine for self-improving agents.

Two graphs: the DATA graph (documents, entities, notes, past episodes — walked by agentic GraphRAG) and the
SKILL graph (versioned graphs of operations: model reasoning, tool calls over MCP and HTTP APIs, code,
sub-skills and recursive sub-agents). Feedback flows backward through what ran and changes the skills,
the playbook and the harness — only through validated, reversible edits.
"""
from ._version import __version__
from .agent.recursive import Result
from .engine import Engine
from .models import EchoModel, ScriptedModel
from .skills.ir import Edge, Op, SkillGraph
from .workspace import Workspace

__all__ = ["__version__", "Engine", "Result", "Workspace", "SkillGraph", "Op", "Edge", "EchoModel", "ScriptedModel"]
