"""Pygmalion — synthetic personas that live in time.

A persona has an invariant core (id, birth date, a traits text), a Big Five profile that moves with age and with
what happens to them, and a timeline of dated events it recalls *as of* a date — never anything later. The
simulator reads it to order candidate results and to estimate how easy each step of an app would be for the
persona.

It is a plug-in for Neuronium (a Simulator: ``predict`` and ``simulate``) and works without it. It imports no
other framework. ``PersonaSimulator`` is a deterministic reference simulator for wiring and tests, not a
validated model of a person; its predictions are advice, journaled by the host as ``origin: simulated``, and
they never train anything.
"""
from ._version import __version__
from .persona import (AGE_TRENDS, FORMAT, GENERIC_STAGES, TRAITS, Event, Persona, age_trend, load_personas,
                      save_personas)
from .simulator import PersonaSimulator, polarity

__all__ = ["__version__", "Persona", "Event", "PersonaSimulator", "load_personas", "save_personas", "polarity",
           "age_trend", "AGE_TRENDS", "GENERIC_STAGES", "TRAITS", "FORMAT"]
