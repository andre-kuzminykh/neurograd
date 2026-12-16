"""Pygmalion — personas that live in time.

A persona has an invariant core (id, name, birth date, a traits text), a Big Five profile that moves with age and
with what happens to them, how it looks, sounds and carries itself (Human), a timeline of records about itself in
the third person, cut by the epochs of Ryzhov's systemic periodization (Self), and the people around it (Social) —
all *as of* a date, never anything later. Its past is a pyramid of summaries, from the whole life down to
yesterday, consolidated as each period closes and rewritten by reflection later. The persona-time prompt assembles
it for one moment.

An AI assistant is a persona too (``kind="assistant"``), and so is each of its users: ``Memory`` keeps them, the
relations between them, and their summaries, and gives the assistant what it needs to talk with one user, with
nothing from any other. The simulator reads a persona to order candidate results and to estimate how easy each
step of an app would be for it.

It is a plug-in for Neuronium (a Simulator: ``predict`` and ``simulate``) and works without it. It imports no
other framework and makes no model call of its own. ``PersonaSimulator`` is a deterministic reference simulator
for wiring and tests, not a validated model of a person; its predictions are advice, journaled by the host as
``origin: simulated``, and they never train anything.
"""
from ._version import __version__
from .human import HUMAN_KINDS, Layer
from .memory import CONTEXT_FORMAT, MEMORY_FORMAT, Memory
from .periods import LEVELS, Period, Pyramid, pyramid
from .persona import (AGE_TRENDS, FORMAT, FORMAT_0, GENERIC_STAGES, KINDS, TRAITS, Event, Persona, age_trend,
                      load_personas, save_personas)
from .prompt import PTP_FORMAT, persona_time_prompt
from .selfhood import Selfhood
from .simulator import PersonaSimulator, polarity
from .social import Relation
from .stages import MOTIVATIONS, RYZHOV_2012, RYZHOV_EPOCHS, RYZHOV_STAGES, Epoch, Motivation
from .summaries import (HIGHLIGHT, Extractive, ModelSummarizer, Summaries, Summarizer, Summary, SummaryRequest,
                        consolidate, reflect)

__all__ = ["__version__", "Persona", "Event", "Layer", "Relation", "Selfhood", "PersonaSimulator", "Memory",
           "persona_time_prompt", "load_personas", "save_personas", "polarity", "age_trend", "pyramid", "Period",
           "Pyramid", "Summary", "Summaries", "SummaryRequest", "Summarizer", "Extractive", "ModelSummarizer",
           "consolidate", "reflect", "AGE_TRENDS", "GENERIC_STAGES", "RYZHOV_STAGES", "RYZHOV_EPOCHS", "RYZHOV_2012",
           "MOTIVATIONS", "Epoch", "Motivation", "HUMAN_KINDS", "TRAITS", "KINDS", "LEVELS", "HIGHLIGHT", "FORMAT",
           "FORMAT_0", "PTP_FORMAT", "MEMORY_FORMAT", "CONTEXT_FORMAT"]
