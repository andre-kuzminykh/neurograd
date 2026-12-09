"""Typed business records: an ER schema, bi-temporal records and links, as-of agentic RAG with an evidence gate,
and schema-derived checks whose false alarms are measured."""
from .alarms import Alarms
from .rag import RecordsRAG, answer_alarms
from .schema import Schema, day, instant, show
from .store import Records

__all__ = ["Alarms", "Records", "RecordsRAG", "Schema", "answer_alarms", "day", "instant", "show"]
