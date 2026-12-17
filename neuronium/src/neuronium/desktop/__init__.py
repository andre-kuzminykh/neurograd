"""Computer Use: the desktop as one more place Neuronium's operations run, under the same registry and gate.

``contract`` names the operations and how a command ends; ``policy`` decides by code who may do what; ``runtime`` is
the part on the person's computer (the session, the kill switch, the checks before and after each action);
``mock`` is a fixture desktop for tests and the demo; ``adapter`` makes the operations tools of the registry and
records every command and outcome in the run. Off unless the config's ``desktop`` section is enabled.
"""
from .adapter import Desktop, LocalLink, desktop_tools, render
from .contract import ERRORS, OPERATIONS, STATUSES, VERSION, operation
from .mock import MockDesktop
from .policy import Decision, DesktopPolicy
from .runtime import BackendError, DesktopRuntime, Observation, Session

__all__ = ["BackendError", "Decision", "Desktop", "DesktopPolicy", "DesktopRuntime", "ERRORS", "LocalLink",
           "MockDesktop", "OPERATIONS", "Observation", "STATUSES", "Session", "VERSION", "desktop_tools", "operation",
           "render"]
