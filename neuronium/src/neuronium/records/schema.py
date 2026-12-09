"""The ER schema that types the record layer: entities with attributes, relations with cardinality, and rules.

    {"format": "neuronium.er/1", "name": "demo-company", "version": "1",
     "entities": {"INVOICE": {"description": "…", "key": "number", "fresh_days": 30,
                              "attributes": {"amount": {"type": "number", "min": 0, "required": true}, …},
                              "rules": [{"kind": "after", "attr": "due", "than": "issued"},
                                        {"kind": "total", "via": "SETTLES", "sum": "amount", "max": "amount"}]}},
     "relations": {"SETTLES": {"from": "PAYMENT", "to": "INVOICE", "cardinality": "N:1", "required": true}}}

* **Attribute types:** ``string``, ``text``, ``number``, ``integer``, ``bool``, ``date``, ``enum`` (with
  ``values``); ``required``, ``min`` and ``max`` constrain them, and ``unit: currency`` marks an amount.
* **Keys:** an entity's ``key`` attribute names its records: ``invoice:INV-7``.
* **Freshness:** ``fresh_days`` is how long a record of the type stays trustworthy without being confirmed
  again — an invoice's status a month, a customer's segment a year.
* **Cardinality** reads from → to: ``N:1`` lets each *from* record link to one *to* record at a time (a person
  works in one department), ``1:N`` gives each *to* record one *from* record (a project has one owner),
  ``1:1`` both, ``N:M`` neither. ``required`` relations must exist for every *from* record.
* **Rules:** ``after`` (one date attribute is not earlier than another) and ``total`` (the sum of an attribute
  over linked records does not exceed an attribute of this one: payments never exceed the invoice).

The schema is pluggable: a workspace names its own file (``records.schema``), or ``demo`` for the bundled one.
Every structural fact becomes a **check** with a stable id (``required:INVOICE.amount``, ``enum:INVOICE.status``,
``link-required:BILLS``, ``total:INVOICE.SETTLES`` …). Checks derived from a schema are not trusted blindly:
an ontology's checks raise false alarms too, and an agent made to "fix" what was right gets worse (What does an
ontology catch?, arXiv:2610.37809). So every alarm is settled by a person in the end, and each check's
false-alarm rate is measured (``records.alarms``).
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from ..util import stems

FORMAT = "neuronium.er/1"
TYPES = ("string", "text", "number", "integer", "bool", "date", "enum")
CARDINALITIES = ("1:1", "1:N", "N:1", "N:M")
RULE_KINDS = ("after", "total")
DEMO = Path(__file__).with_name("demo-schema.json")
_STAMP = "%Y-%m-%dT%H:%M:%S"


# -- time: one form for every moment the record layer stores and compares ----------------------------------------
def instant(value: Any = None) -> str:
    """A moment as ``YYYY-MM-DDTHH:MM:SS`` in UTC (now, when no value is given). Dates are midnight."""
    if value is None or value == "":
        return datetime.now(timezone.utc).strftime(_STAMP)
    if isinstance(value, datetime):
        dt = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    else:
        text = str(value).strip().replace(" ", "T", 1)
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError as exc:
            raise ValueError(f"not a date or a time: {value!r} (use YYYY-MM-DD or an ISO time)") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime(_STAMP)


def day(value: Any = None) -> str:
    return instant(value)[:10]


def show(moment: str | None) -> str:
    """A stored moment for people: the date alone at midnight, else date and time."""
    if not moment:
        return "open"
    return moment[:10] if moment.endswith("T00:00:00") else moment.replace("T", " ")


def days_between(a: str, b: str) -> float:
    return (datetime.strptime(b, _STAMP) - datetime.strptime(a, _STAMP)).total_seconds() / 86400


# -- the schema ------------------------------------------------------------------------------------------------------
def check_schema(data: Any) -> list[str]:
    """What is wrong with a schema document ([] when nothing is)."""
    if not isinstance(data, dict):
        return ["a schema is a JSON object"]
    problems = []
    if data.get("format") != FORMAT:
        problems.append(f"format is {FORMAT!r}")
    entities, relations = data.get("entities"), data.get("relations") or {}
    if not isinstance(entities, dict) or not entities:
        return problems + ["entities is a non-empty object"]
    if not isinstance(relations, dict):
        return problems + ["relations is an object"]
    for name, ent in entities.items():
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", str(name)):
            problems.append(f"entity {name!r}: names are UPPER_CASE")
        attrs = (ent or {}).get("attributes") if isinstance(ent, dict) else None
        if not isinstance(attrs, dict) or not attrs:
            problems.append(f"{name}: attributes is a non-empty object")
            continue
        for a, spec in attrs.items():
            kind = (spec or {}).get("type") if isinstance(spec, dict) else None
            if kind not in TYPES:
                problems.append(f"{name}.{a}: type is one of {', '.join(TYPES)}")
            elif kind == "enum" and not (spec.get("values") and isinstance(spec["values"], list)):
                problems.append(f"{name}.{a}: an enum lists its values")
        key = ent.get("key")
        if key is not None and key not in attrs:
            problems.append(f"{name}: the key {key!r} is not an attribute")
        if ent.get("fresh_days") is not None and not isinstance(ent["fresh_days"], (int, float)):
            problems.append(f"{name}: fresh_days is a number of days")
        for rule in ent.get("rules") or []:
            kind = (rule or {}).get("kind")
            if kind not in RULE_KINDS:
                problems.append(f"{name}: rule kind is one of {', '.join(RULE_KINDS)}")
            elif kind == "after" and not (rule.get("attr") in attrs and rule.get("than") in attrs):
                problems.append(f"{name}: an after rule names two of its attributes")
            elif kind == "total":
                rel = relations.get(rule.get("via") or "")
                if not rel or rel.get("to") != name or rule.get("max") not in attrs:
                    problems.append(f"{name}: a total rule sums over a relation into {name} and names its max")
                elif rule.get("sum") not in ((entities.get(rel.get("from")) or {}).get("attributes") or {}):
                    problems.append(f"{name}: the total rule's sum is not an attribute of {rel.get('from')}")
    for name, rel in relations.items():
        if not isinstance(rel, dict):
            problems.append(f"relation {name!r} is an object")
            continue
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", str(name)):
            problems.append(f"relation {name!r}: names are UPPER_CASE")
        for end in ("from", "to"):
            if rel.get(end) not in entities:
                problems.append(f"{name}: {end} names an entity")
        if rel.get("cardinality", "N:M") not in CARDINALITIES:
            problems.append(f"{name}: cardinality is one of {', '.join(CARDINALITIES)}")
    return problems


class Schema:
    def __init__(self, data: dict[str, Any]) -> None:
        problems = check_schema(data)
        if problems:
            raise ValueError("not a valid ER schema: " + "; ".join(problems[:6]))
        self.data = data
        self.name = str(data.get("name") or "schema")
        self.version = str(data.get("version") or "1")
        self.description = str(data.get("description") or "")
        self.entities: dict[str, dict[str, Any]] = data["entities"]
        self.relations: dict[str, dict[str, Any]] = data.get("relations") or {}
        self._stems = {t: set(stems(t.replace("_", " "))) for t in self.entities}

    @classmethod
    def load(cls, source: "str | Path | dict[str, Any]") -> "Schema":
        if isinstance(source, dict):
            return cls(source)
        if str(source).strip().lower() == "demo":
            return cls(json.loads(DEMO.read_text(encoding="utf-8")))
        path = Path(source)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError as exc:
            raise ValueError(f"no schema file at {path}") from exc
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name} is not JSON: {exc}") from exc
        return cls(data)

    def to_dict(self) -> dict[str, Any]:
        return self.data

    @property
    def id(self) -> str:
        return f"{self.name}/{self.version}"

    # -- names ------------------------------------------------------------------------------------------------
    def entity_name(self, name: str) -> str:
        """The entity a name means: exact (any case) or by its stems ("invoices" → INVOICE). KeyError if none."""
        upper = str(name).strip().upper()
        if upper in self.entities:
            return upper
        want = set(stems(str(name)))
        for ent, st in self._stems.items():
            if want and st and want == st:
                return ent
        raise KeyError(f"no entity {name!r} in the schema {self.id} (it has {', '.join(self.entities)})")

    def relation_name(self, name: str) -> str:
        upper = str(name).strip().upper()
        if upper not in self.relations:
            raise KeyError(f"no relation {name!r} in the schema {self.id} (it has {', '.join(self.relations)})")
        return upper

    def entity(self, name: str) -> dict[str, Any]:
        return self.entities[self.entity_name(name)]

    def relation(self, name: str) -> dict[str, Any]:
        return self.relations[self.relation_name(name)]

    def mentioned(self, text: str) -> list[str]:
        """Entity types a text names ("which invoices are overdue?" → INVOICE)."""
        words = set(stems(text))
        return [t for t, st in self._stems.items() if st and st <= words]

    def attributes(self, etype: str) -> dict[str, dict[str, Any]]:
        return self.entity(etype)["attributes"]

    def key_of(self, etype: str) -> str | None:
        return self.entity(etype).get("key")

    def fresh_days(self, etype: str) -> float | None:
        value = self.entity(etype).get("fresh_days")
        return None if value is None else float(value)

    # -- values -------------------------------------------------------------------------------------------------
    def coerce(self, etype: str, attrs: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        """Values in their attribute's type (``"1200"`` → 1200.0, dates as YYYY-MM-DD) and the problems found:
        unknown attributes, values of the wrong type, enum values not listed, bounds broken."""
        spec = self.attributes(etype)
        out: dict[str, Any] = {}
        problems: list[str] = []
        for name, value in (attrs or {}).items():
            if name not in spec:
                problems.append(f"{etype}.{name}: not an attribute of {etype}")
                continue
            if value is None or value == "":
                continue
            kind = spec[name]["type"]
            try:
                out[name] = _cast(kind, value)
            except (TypeError, ValueError):
                problems.append(f"{etype}.{name}: {value!r} is not a {kind}")
                continue
            if kind == "enum" and out[name] not in spec[name]["values"]:
                problems.append(f"{etype}.{name}: {value!r} is not one of {', '.join(map(str, spec[name]['values']))}")
            if kind in ("number", "integer"):
                if spec[name].get("min") is not None and out[name] < spec[name]["min"]:
                    problems.append(f"{etype}.{name}: {out[name]} is below {spec[name]['min']}")
                if spec[name].get("max") is not None and out[name] > spec[name]["max"]:
                    problems.append(f"{etype}.{name}: {out[name]} is above {spec[name]['max']}")
        return out, problems

    def missing(self, etype: str, attrs: dict[str, Any]) -> list[str]:
        return [f"{etype}.{a}: required" for a, s in self.attributes(etype).items()
                if s.get("required") and (attrs.get(a) is None or attrs.get(a) == "")]

    def broken_rules(self, etype: str, attrs: dict[str, Any]) -> list[tuple[str, str]]:
        """Rules a record's own values break: (check id, why). Rules over links are the audit's."""
        out = []
        for rule in self.entity(etype).get("rules") or []:
            if rule["kind"] == "after":
                a, b = attrs.get(rule["attr"]), attrs.get(rule["than"])
                if a is not None and b is not None and str(a) < str(b):
                    out.append((f"after:{etype}.{rule['attr']}",
                                f"{rule['attr']} {a} is before {rule['than']} {b}"))
        return out

    # -- checks ---------------------------------------------------------------------------------------------------
    def checks(self) -> list[dict[str, Any]]:
        """Every check the schema implies, each with a stable id and a sentence a person can read."""
        out: list[dict[str, Any]] = []
        for ent, spec in self.entities.items():
            for a, s in spec["attributes"].items():
                if s.get("required"):
                    out.append({"id": f"required:{ent}.{a}", "text": f"every {ent} has its {a}"})
                if s["type"] == "enum":
                    out.append({"id": f"enum:{ent}.{a}", "text": f"{ent}.{a} is one of {', '.join(map(str, s['values']))}"})
                if s.get("min") is not None or s.get("max") is not None:
                    out.append({"id": f"range:{ent}.{a}", "text": f"{ent}.{a} stays within its bounds"})
            for rule in spec.get("rules") or []:
                if rule["kind"] == "after":
                    out.append({"id": f"after:{ent}.{rule['attr']}",
                                "text": f"{ent}.{rule['attr']} is not before {ent}.{rule['than']}"})
                else:
                    out.append({"id": f"total:{ent}.{rule['via']}",
                                "text": f"the {rule['sum']} of records linked by {rule['via']} does not exceed the "
                                        f"{ent}'s {rule['max']}"})
        for rel, spec in self.relations.items():
            out.append({"id": f"link-ref:{rel}", "text": f"{rel} links a {spec['from']} to a {spec['to']} that both "
                                                        f"exist while the link holds"})
            if spec.get("required"):
                out.append({"id": f"link-required:{rel}", "text": f"every {spec['from']} has a {rel} link"})
            if spec.get("cardinality", "N:M") != "N:M":
                out.append({"id": f"cardinality:{rel}", "text": f"{rel} is {spec['cardinality']}"})
        out.append({"id": "answer-enum", "text": "an answer states the status a cited record has"})
        out.append({"id": "answer-number", "text": "an answer states the amounts a cited record has"})
        return out

    def describe(self, types: list[str] | None = None, *, width: int = 2400) -> str:
        """The schema in a few lines, for a prompt or a person."""
        lines = [f"Schema {self.id}: {self.description}".strip()]
        for ent, spec in self.entities.items():
            if types and ent not in types:
                continue
            attrs = ", ".join(f"{a}{'*' if s.get('required') else ''}:{s['type']}"
                              + (f"({'/'.join(map(str, s['values']))})" if s["type"] == "enum" else "")
                              for a, s in spec["attributes"].items())
            lines.append(f"- {ent} [key {spec.get('key') or '-'}]: {attrs}")
        for rel, spec in self.relations.items():
            if types and spec["from"] not in types and spec["to"] not in types:
                continue
            lines.append(f"- {spec['from']} -{rel} ({spec.get('cardinality', 'N:M')})-> {spec['to']}")
        text = "\n".join(lines)
        return text if len(text) <= width else text[: width - 1] + "…"


def parse_number(text: Any) -> float:
    """A number as people write it: ``1200``, ``1 200``, ``1,200.50``, ``1.200,50``, ``1,5``."""
    if isinstance(text, bool):
        raise TypeError("a flag is not a number")
    if isinstance(text, (int, float)):
        return float(text)
    s = str(text).strip().replace("\u00a0", "").replace(" ", "").replace("'", "")
    if "," in s and "." in s:
        s = s.replace(",", "") if s.rfind(".") > s.rfind(",") else s.replace(".", "").replace(",", ".")
    elif "," in s:
        head, _, tail = s.rpartition(",")
        s = s.replace(",", "") if len(tail) == 3 and head.lstrip("-").isdigit() else s.replace(",", ".")
    return float(s)


def _cast(kind: str, value: Any) -> Any:
    if kind in ("string", "text", "enum"):
        return str(value).strip()
    if kind == "number":
        return parse_number(value)
    if kind == "integer":
        number = parse_number(value)
        if number != int(number):
            raise ValueError
        return int(number)
    if kind == "bool":
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in ("true", "yes", "1"):
            return True
        if text in ("false", "no", "0"):
            return False
        raise ValueError
    if kind == "date":
        return day(value)
    raise ValueError(kind)
