"""Pygmalion — personas that live in time.

A persona has an invariant core (id, name, birth date, a traits text), a Big Five profile that moves with age and
with what happens to them, how it looks, sounds and carries itself (Human), a timeline of records about itself in
the third person, cut by the epochs of Ryzhov's systemic periodization (Self), and the people around it (Social) —
all *as of* a date, never anything later. The persona-time prompt assembles them for one moment. The simulator
reads a persona to order candidate results and to estimate how easy each step of an app would be for it.

It is a plug-in for Neuronium (a Simulator: ``predict`` and ``simulate``) and works without it. It imports no
other framework. ``PersonaSimulator`` is a deterministic reference simulator for wiring and tests, not a
validated model of a person; its predictions are advice, journaled by the host as ``origin: simulated``, and
they never train anything.
"""
from ._version import __version__
from .human import HUMAN_KINDS, Layer
from .persona import (AGE_TRENDS, FORMAT, FORMAT_0, GENERIC_STAGES, TRAITS, Event, Persona, age_trend,
                      load_personas, save_personas)
from .prompt import PTP_FORMAT, persona_time_prompt
from .selfhood import Selfhood
from .simulator import PersonaSimulator, polarity
from .social import Relation
from .stages import MOTIVATIONS, RYZHOV_2012, RYZHOV_EPOCHS, RYZHOV_STAGES, Epoch, Motivation

__all__ = ["__version__", "Persona", "Event", "Layer", "Relation", "Selfhood", "PersonaSimulator",
           "persona_time_prompt", "load_personas", "save_personas", "polarity", "age_trend", "AGE_TRENDS",
           "GENERIC_STAGES", "RYZHOV_STAGES", "RYZHOV_EPOCHS", "RYZHOV_2012", "MOTIVATIONS", "Epoch", "Motivation",
           "HUMAN_KINDS", "TRAITS", "FORMAT", "FORMAT_0", "PTP_FORMAT"]
