"""Where rows are kept: the tables of the workspace itself, a database that speaks SQL, and Redis.

The workspace's own tables need no service and no key: a process writes a row down and another reads it. A row has its number
(``id``) and when it came and changed (``createdAt``, ``updatedAt``) beside its fields. SQLite comes with Python; PostgreSQL and
MySQL need their drivers (``pip install 'neuronium[postgres]'``, ``pip install pymysql``).
"""
from __future__ import annotations

import datetime as dt
import decimal
import json
import re
import socket
import sqlite3
import ssl
import threading
import urllib.parse
from typing import TYPE_CHECKING, Any, Callable, Iterable

from ..skills import remembered
from ..skills.rows import RowsError, judged, typed
from ..tools.base import ToolError, Unsure
from ..util import as_text, clip, now
from . import LIMIT, Api, does

if TYPE_CHECKING:  # pragma: no cover
    from ..store import Store

MOST = 200_000  # rows of one table of the workspace
OWN = ("id", "createdAt", "updatedAt")  # what every row has by itself
TABLES = """
CREATE TABLE IF NOT EXISTS own_tables (name TEXT PRIMARY KEY, columns TEXT, created TEXT);
CREATE TABLE IF NOT EXISTS own_rows (
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, row TEXT, call TEXT, created TEXT, updated TEXT);
CREATE INDEX IF NOT EXISTS own_rows_name ON own_rows(name);
"""
# what a condition may ask, in words that people and other systems use for it
ASKS = {"=": "=", "eq": "=", "equals": "=", "is": "=", "!=": "!=", "neq": "!=", "<": "<", "lt": "<", "<=": "<=", "lte": "<=", ">": ">", "gt": ">",
        ">=": ">=", "gte": ">=", "like": "like", "ilike": "ilike", "contains": "has", "has": "has", "starts": "starts", "ends": "ends", "empty": "empty",
        "filled": "filled", "isEmpty": "empty", "isNotEmpty": "filled", "isTrue": "true", "isFalse": "false", "true": "true", "false": "false"}


def conditions(where: Any) -> list[tuple[str, str, Any]]:
    """What rows are looked for by: ``{"status": "new"}``, or ``[{"column": "total", "is": ">", "value": 100}]``."""
    if isinstance(where, dict):
        where = [where] if where.get("column") and set(where) <= {"column", "is", "value"} else [{"column": k, "value": v} for k, v in where.items()]
    out = []
    for w in where or []:
        if not isinstance(w, dict) or not str(w.get("column") or "").strip():
            continue
        asks = ASKS.get(str(w.get("is") or "="))
        if asks is None:
            raise ToolError(f"a condition cannot ask {w['is']!r}: use one of {', '.join(k for k in ASKS if k in ('=', '!=', '<', '<=', '>', '>='))}, "
                            "like, ilike, contains, starts, ends, empty, filled, true, false")
        out.append((str(w["column"]).strip(), asks, w.get("value")))
    return out


# -- the workspace's own tables --------------------------------------------------------------------------------------------------
class Tables:
    """The tables of a workspace, in its own file."""

    def __init__(self, store: "Store") -> None:
        self.store = store
        if store.one("SELECT 1 AS n FROM sqlite_master WHERE type='index' AND name='own_rows_name'") is None:
            store.db.executescript(TABLES)

    def all(self) -> list[dict[str, Any]]:
        counts = {r["name"]: r["n"] for r in self.store.query("SELECT name, COUNT(*) AS n FROM own_rows GROUP BY name")}
        return [{"name": r["name"], "columns": json.loads(r["columns"]), "rows": counts.get(r["name"], 0), "createdAt": r["created"]}
                for r in self.store.query("SELECT * FROM own_tables ORDER BY name")]

    def columns(self, name: str) -> dict[str, str] | None:
        row = self.store.one("SELECT columns FROM own_tables WHERE name=?", [name])
        return json.loads(row["columns"]) if row else None

    def make(self, name: str, columns: dict[str, str]) -> None:
        self.store.execute("INSERT OR REPLACE INTO own_tables (name, columns, created) VALUES (?,?,COALESCE((SELECT created FROM own_tables "
                           "WHERE name=?),?))", [name, json.dumps(columns, ensure_ascii=False), name, now()])

    def rows(self, name: str, where: list[tuple[str, str, Any]], any_: bool = False) -> list[dict[str, Any]]:
        out = []
        for r in self.store.query("SELECT * FROM own_rows WHERE name=? ORDER BY id", [name]):
            row = {"id": r["id"], "createdAt": r["created"], "updatedAt": r["updated"], **json.loads(r["row"])}
            if fits(row, where, any_):
                out.append(row)
        return out


def fits(row: dict[str, Any], where: list[tuple[str, str, Any]], any_: bool = False) -> bool:
    if not where:
        return True
    try:
        return (any if any_ else all)(_asked(row.get(c), asks, v) for c, asks, v in where)
    except RowsError as exc:
        raise ToolError(str(exc)) from None


def _asked(had: Any, asks: str, value: Any) -> bool:
    if asks in ("like", "ilike"):  # % is any text, _ any letter
        pattern = "".join(".*" if c == "%" else "." if c == "_" else re.escape(c) for c in as_text(value))
        return re.fullmatch(pattern, as_text(had if had is not None else ""), re.S | (re.I if asks == "ilike" else 0)) is not None
    if asks in ("=", "!=") and had is not None and value is not None and type(had) is not type(value) and not isinstance(had, (dict, list)):
        same = as_text(had).lower() == as_text(value).lower() if isinstance(had, bool) or isinstance(value, bool) else as_text(had) == as_text(value)
        return same is (asks == "=")
    return judged(had, asks, value)


def _tables(api: Api) -> Tables:
    engine = getattr(api.t.ctx, "engine", None)
    if engine is None:
        raise ToolError("the tables of the workspace are kept with its runs: a step of a process works with them")
    return Tables(engine.store)


_LOCK = threading.RLock()


def _known(tables: Tables, name: str) -> dict[str, str]:
    columns = tables.columns(name)
    if columns is None:
        there = ", ".join(repr(t["name"]) for t in tables.all())
        raise ToolError(f"there is no table {name!r}" + (f": there are {there}" if there else ": make it first, or add a row to it"))
    return columns


def _row(row: Any, columns: dict[str, str]) -> dict[str, Any]:
    """The fields of a row, each of the type its column is of."""
    if not isinstance(row, dict):
        raise ToolError("a row is to be a record: the name of each column, and what goes into it")
    out = {}
    for k, v in row.items():
        if k in OWN:
            continue
        try:
            out[str(k)] = typed(v, columns.get(str(k)) or "", str(k)) if v not in (None, "") else None if columns.get(str(k)) else v
        except ValueError as exc:
            raise ToolError(str(exc)) from None
    return out


@does("tables.add")
def add(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    """Adds rows. A table that is not there is made of them; a step that is done again after a stop adds nothing twice."""
    tables, name = _tables(api), str(a["table"])
    with _LOCK, tables.store.transaction(durable=True):
        return _added(api, tables, name, a["rows"] if isinstance(a["rows"], list) else [a["rows"]])


def _added(api: Api, tables: Tables, name: str, given: list[Any]) -> list[dict[str, Any]]:
    of = remembered.who(api.t.ctx)
    call = of.call if of is not None else ""
    columns = tables.columns(name)
    rows = [_row(r, columns or {}) for r in given]
    more = {k: "" for r in rows for k in r if k not in (columns or {})}
    if columns is None or more:
        tables.make(name, {**(columns or {}), **more})
    if call:
        had = tables.store.query("SELECT id FROM own_rows WHERE name=? AND call=?", [name, call])
        if had:
            return [r for r in tables.rows(name, []) if r["id"] in {h["id"] for h in had}]
    there = tables.store.one("SELECT COUNT(*) AS n FROM own_rows WHERE name=?", [name])
    if there and there["n"] + len(rows) > MOST:
        raise ToolError(f"the table {name!r} has {there['n']:,} rows, and {MOST:,} are kept: for more, use a database")
    ids, ts = [], now()
    for row in rows:
        ids.append(tables.store.execute("INSERT INTO own_rows (name, row, call, created, updated) VALUES (?,?,?,?,?)", [
            name, json.dumps(row, ensure_ascii=False, default=str), call, ts, ts]).lastrowid)
    return [{"id": i, "createdAt": ts, "updatedAt": ts, **row} for i, row in zip(ids, rows)]


@does("tables.find")
def find(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    tables, name = _tables(api), str(a["table"])
    _known(tables, name)
    rows = tables.rows(name, conditions(a.get("where")), bool(a.get("any")))
    if a.get("order"):
        rows.sort(key=lambda r: (r.get(a["order"]) is None, isinstance(r.get(a["order"]), str), r.get(a["order"])
                                 if isinstance(r.get(a["order"]), (int, float, str)) else as_text(r.get(a["order"]))), reverse=bool(a.get("down")))
    return rows if a.get("all") else rows[:int(a.get("limit") or LIMIT)]


@does("tables.has")
def has(api: Api, a: dict[str, Any]) -> list[Any]:
    """Lets a row go on when the table has one like it, or when it has none (``not_there``)."""
    tables, name = _tables(api), str(a["table"])
    found = bool(tables.columns(name) is not None and tables.rows(name, conditions(a.get("where")), bool(a.get("any"))))
    return [a.get("row") or {}] if found is not bool(a.get("not_there")) else []


@does("tables.change")
def change(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    return _change(api, a, False)


@does("tables.put")
def put(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    return _change(api, a, True)


def _change(api: Api, a: dict[str, Any], add_: bool) -> list[dict[str, Any]]:
    tables, name, asked = _tables(api), str(a["table"]), conditions(a.get("where"))
    if not asked:
        raise ToolError("say which rows are to be changed (where)")
    with _LOCK, tables.store.transaction(durable=True):
        columns = tables.columns(name) if add_ else _known(tables, name)
        row = _row(a["row"], columns or {})
        found = tables.rows(name, asked, bool(a.get("any"))) if columns is not None else []
        if not found and add_:
            return _added(api, tables, name, [row])
        more = {k: "" for k in row if k not in (columns or {})}
        if more:
            tables.make(name, {**(columns or {}), **more})
        ts = now()
        out = []
        for was in found:
            made = {**{k: v for k, v in was.items() if k not in OWN}, **row}
            tables.store.execute("UPDATE own_rows SET row=?, updated=? WHERE id=?", [json.dumps(made, ensure_ascii=False, default=str), ts, was["id"]])
            out.append({"id": was["id"], "createdAt": was["createdAt"], "updatedAt": ts, **made})
    return out


@does("tables.remove")
def remove(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    tables, name, asked = _tables(api), str(a["table"]), conditions(a.get("where"))
    if not asked and not a.get("every"):
        raise ToolError("say which rows go (where), or that every one does (every)")
    _known(tables, name)
    with _LOCK, tables.store.transaction(durable=True):
        found = tables.rows(name, asked, bool(a.get("any")))
        for r in found:
            tables.store.execute("DELETE FROM own_rows WHERE id=?", [r["id"]])
    return found


@does("tables.make")
def make(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    """Makes a table with its columns; one that is there gets the columns it lacks."""
    tables, name, said = _tables(api), str(a["table"]), a.get("columns")
    if isinstance(said, list):
        said = {str(c.get("name")): c.get("type") for c in said if isinstance(c, dict) and c.get("name")} if any(isinstance(c, dict) for c in said) else \
            {str(c): "" for c in said}
    kinds = {"string": "text", "boolean": "yesno", "bool": "yesno", "": "", "any": ""}
    columns = {str(k): kinds.get(str(v or "").lower(), str(v or "").lower()) for k, v in (said or {}).items() if str(k) not in OWN}
    if odd := [v for v in columns.values() if v not in ("", "text", "number", "yesno", "date", "list", "record")]:
        raise ToolError(f"a column cannot be of the type {odd[0]!r}: there are text, number, yesno, date, list, record")
    with _LOCK, tables.store.transaction(durable=True):
        had = tables.columns(name)
        tables.make(name, {**(had or {}), **{k: v for k, v in columns.items() if k not in (had or {})}})
    return next(({**t, "id": name, "made": had is None} for t in tables.all() if t["name"] == name), {})


@does("tables.drop")
def drop(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    tables, name = _tables(api), str(a["table"])
    _known(tables, name)
    with _LOCK, tables.store.transaction(durable=True):
        gone = tables.store.execute("DELETE FROM own_rows WHERE name=?", [name]).rowcount
        tables.store.execute("DELETE FROM own_tables WHERE name=?", [name])
    return {"name": name, "rows": gone}


@does("tables.list")
def tables_(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    return _tables(api).all()


# -- a database that speaks SQL -----------------------------------------------------------------------------------------------------------
AT = "\0"  # where a value goes, in a text of SQL that is made here: nobody writes it


class Sql:
    """One way to talk to a database: how it is opened, how a place for a value and a name are written."""

    mark = "%s"
    quote = '"'

    def __init__(self, api: Api) -> None:
        self.api, self.values = api, api.signed.values
        self.db: Any = None

    def open(self) -> Any:
        raise NotImplementedError

    def name(self, said: Any) -> str:
        """A name of a table or a column, in the quotes of the database: it is a name, whatever stands in it."""
        parts = [str(p).strip() for p in (said if isinstance(said, list) else str(said).split("."))]
        if not all(parts) or any("\0" in p for p in parts):
            raise ToolError(f"{clip(as_text(said), 60)!r} is no name of a table or a column")
        return ".".join(self.quote + p.replace(self.quote, self.quote * 2) + self.quote for p in parts)

    def run(self, text: str, values: Iterable[Any] = ()) -> tuple[list[dict[str, Any]], int]:
        """The rows that a query gives, and how many it changed. ``text`` has ``AT`` where a value goes."""
        cursor, given = self.db.cursor(), [_value(v) for v in values]
        try:
            if not given:  # (a driver looks for its marks only when there are values)
                cursor.execute(text)
            else:
                cursor.execute((text.replace("%", "%%") if self.mark == "%s" else text).replace(AT, self.mark), given)
            rows = [dict(zip([c[0] for c in cursor.description], map(_plain, row))) for row in cursor.fetchall()] if cursor.description else []
            return rows, cursor.rowcount
        finally:
            cursor.close()

    returning = True  # it can give the rows it wrote

    def __enter__(self) -> "Sql":
        try:
            self.db = self.open()
        except ImportError:
            raise ToolError(f"{self.api.app.title[0]} needs its driver: pip install {self.driver}") from None
        except Exception as exc:  # each driver has faults of its own
            raise ToolError(f"{self.api.app.title[0]} cannot be opened: {clip(str(exc).strip(), 400)}") from None
        return self

    driver = ""

    def __exit__(self, kind: Any, exc: Any, tb: Any) -> bool:
        lost = False
        try:
            self.db.rollback() if exc is not None else self.db.commit()
        except Exception as fault:
            lost, exc = exc is None, exc or fault
        finally:
            try:
                self.db.close()
            except Exception:  # it is gone already
                pass
        if exc is not None and not isinstance(exc, ToolError) and isinstance(exc, Exception):
            said = f"{self.api.app.title[0]}: {clip(str(exc).strip() or type(exc).__name__, 500)}"
            raise (Unsure(f"{said}. Whether it was done is not known: look before doing it again") if lost else ToolError(said)) from None
        return False


class Sqlite(Sql):
    mark = "?"

    def open(self) -> Any:
        path = (self.api.t.root / self.values.get("path", "")).resolve() if self.values.get("path") else None
        if path is None or not path.parent.is_dir():
            raise ToolError(f"the connection {self.api.name!r} does not say which file the database is")
        return sqlite3.connect(path, timeout=30)


class Postgres(Sql):
    driver = "'neuronium[postgres]'"

    def open(self) -> Any:
        import psycopg
        v = self.values
        return psycopg.connect(host=v.get("host"), port=int(v.get("port") or 5432), dbname=v.get("database"), user=v.get("user"), password=v.get("password"),
                               connect_timeout=30, **({"sslmode": v["ssl"]} if v.get("ssl") else {}))


class Mysql(Sql):
    quote, driver, returning = "`", "'neuronium[mysql]'", False

    def open(self) -> Any:
        import pymysql
        v = self.values
        return pymysql.connect(host=v.get("host"), port=int(v.get("port") or 3306), database=v.get("database"), user=v.get("user"),
                               password=v.get("password") or "", connect_timeout=30, charset="utf8mb4",
                               **({"ssl": {"ssl": True}} if v.get("ssl") and v["ssl"] != "disable" else {}))


KINDS: dict[str, Callable[[Api], Sql]] = {"sqlite": Sqlite, "postgres": Postgres, "mysql": Mysql}
_APART = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`|--[^\n]*|/\*.*?\*/|\$([A-Za-z_]\w*|)\$.*?\$\1\$|\$(\d+)|\?", re.S)


def placed(text: str, values: list[Any]) -> tuple[str, list[Any]]:
    """A query of a person with the places of its values marked: ``$1``, ``$2`` (each as often as it is needed), or ``?`` in
    their order. What stands in quotes and in remarks is left alone."""
    if not values:
        return text, values
    out: list[Any] = []
    odd: list[int] = []

    def put_(m: re.Match[str]) -> str:
        if not m.group(2):
            return m.group()
        at = int(m.group(2))
        if not 0 < at <= len(values):
            odd.append(at)
            return m.group()
        out.append(values[at - 1])
        return AT
    made = _APART.sub(put_, text)
    if odd:
        raise ToolError(f"the query has a place ${odd[0]}, and {len(values)} value{'' if len(values) == 1 else 's'} came for it")
    if out:
        return made, out
    made = _APART.sub(lambda m: AT if m.group() == "?" else m.group(), text)
    if made.count(AT) != len(values):
        raise ToolError(f"the query has no place for its {len(values)} value{'' if len(values) == 1 else 's'}: write $1, $2 where they go")
    return made, values


def _value(v: Any) -> Any:
    return json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v


def _plain(v: Any) -> Any:
    """A value of a database as a row carries it."""
    if isinstance(v, decimal.Decimal):
        return int(v) if v == v.to_integral_value() and abs(v) < 2 ** 53 else float(v)
    if isinstance(v, (dt.datetime, dt.date, dt.time)):
        return v.isoformat()
    if isinstance(v, dt.timedelta):
        return v.total_seconds()
    if isinstance(v, (bytes, bytearray, memoryview)):
        raw = bytes(v)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.hex()
    return v if v is None or isinstance(v, (str, int, float, bool, dict, list)) else str(v)


def _sql(api: Api) -> Sql:
    return KINDS[api.app.name](api)


# what may stand before a bracket in a query that only reads: words of the language, and functions that change nothing
_PLAIN = set("""in values over exists any all some filter cast as and or on using from join select where not by with when then else limit case
    distinct having between array row partition within lateral union except intersect count sum avg min max round floor ceil ceiling abs mod power sqrt
    sign random coalesce nullif greatest least concat concat_ws lower upper trim ltrim rtrim length char_length substring substr replace split_part
    position left right lpad rpad format initcap reverse repeat regexp_replace regexp_matches regexp_match string_agg array_agg group_concat json_agg
    jsonb_agg json_object_agg jsonb_object_agg json_build_object jsonb_build_object json_build_array to_json to_jsonb row_to_json json_extract
    json_extract_path_text jsonb_array_elements jsonb_array_elements_text json_array_elements unnest array_length cardinality generate_series now
    current_date current_timestamp date datetime time strftime date_trunc date_part extract to_char to_date to_timestamp to_number make_date age
    interval date_add date_sub datediff timestampdiff year month day hour minute week dayofweek date_format str_to_date unix_timestamp from_unixtime
    julianday if ifnull isnull iif row_number rank dense_rank lag lead first_value last_value ntile percentile_cont similarity numeric decimal varchar
    char convert typeof hex md5""".split())


def only_reads(text: str) -> bool:
    """Whether a query of a person changes nothing: one SELECT, nothing in it that writes, and no function of whose own
    doings nothing is known."""
    bare = _APART.sub(" ", text).strip().rstrip(";").strip()
    return bool(re.match(r"(?:select|with|show|explain|describe|values|table)\b", bare, re.I)) and ";" not in bare and not re.search(
        r"\b(?:insert|update|delete|merge|into|drop|alter|create|truncate|grant|revoke|call|do|copy|lock|set|exec|execute|analyze|vacuum)\b",
        bare, re.I) and all(f.lower() in _PLAIN for f in re.findall(r"([A-Za-z_]\w*)\s*\(", bare))


@does("sql.check")
def check_sql(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    with _sql(api) as db:
        db.run("SELECT 1")
    v = api.signed.values
    return {"who": v.get("path") or f"{v.get('user')}@{v.get('host')}/{v.get('database')}"}


@does("sql.query")
def query(api: Api, a: dict[str, Any]) -> Any:
    """Whatever a person wrote in SQL. Values go apart from the text (``$1``): one that looks like SQL stays a value."""
    values = a.get("values")
    values = values if isinstance(values, list) else [values] if values is not None else []
    with _sql(api) as db:
        rows, count = db.run(*placed(str(a["query"]), values))
    return rows if rows or count <= 0 else [{"changed": count}]


def _where(db: Sql, a: dict[str, Any]) -> tuple[str, list[Any]]:
    parts, values = [], []
    for name, asks, value in conditions(a.get("where")):
        said = db.name([name])
        if asks in ("empty", "filled"):
            parts.append(f"{said} IS {'NOT ' if asks == 'filled' else ''}NULL")
        elif asks in ("true", "false"):
            parts.append(f"{said} = {asks.upper()}")
        elif value is None:
            parts.append(f"{said} IS {'NOT ' if asks == '!=' else ''}NULL")
        elif asks in ("has", "starts", "ends"):
            parts.append(f"{said} LIKE {AT} ESCAPE '!'")
            text = as_text(value).replace("!", "!!").replace("%", "!%").replace("_", "!_")
            values.append(f"{'' if asks == 'starts' else '%'}{text}{'' if asks == 'ends' else '%'}")
        elif asks == "ilike":
            parts.append(f"LOWER({said}) LIKE LOWER({AT})")
            values.append(value)
        else:
            parts.append(f"{said} {asks.upper()} {AT}")
            values.append(value)
    return (" WHERE " + (" OR " if a.get("any") else " AND ").join(parts) if parts else ""), values


def _list(rows: Any) -> list[dict[str, Any]]:
    found = [rows] if isinstance(rows, dict) else rows if isinstance(rows, list) else []
    if any(not isinstance(r, dict) for r in found):
        raise ToolError("the rows are to be records: the name of each column, and what goes into it")
    return found


@does("sql.find")
def find_sql(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    with _sql(api) as db:
        where, values = _where(db, a)
        shown = ", ".join(db.name([c]) for c in a["columns"]) if a.get("columns") else "*"
        order = f" ORDER BY {db.name([a['order']])}{' DESC' if a.get('down') else ''}" if a.get("order") else ""
        limit = "" if a.get("all") else f" LIMIT {int(a.get('limit') or LIMIT)}"
        return db.run(f"SELECT {shown} FROM {db.name(a['table'])}{where}{order}{limit}", values)[0]


@does("sql.add")
def add_sql(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    return _write(api, a, None)


@does("sql.put")
def put_sql(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    """Writes rows down by a key: one that is there is changed, one that is not is added."""
    return _write(api, a, [str(c) for c in a["by"]])


def _write(api: Api, a: dict[str, Any], by: list[str] | None) -> list[dict[str, Any]]:
    out = []
    rows = _list(a["rows"])
    with _sql(api) as db:
        for row in rows:
            row = {k: v for k, v in row.items() if v is not None or by}
            if not row:
                raise ToolError("a row has nothing in it")
            names = [db.name([k]) for k in row]
            text = f"INSERT INTO {db.name(a['table'])} ({', '.join(names)}) VALUES ({', '.join([AT] * len(row))})"
            if by is not None:
                if odd := [c for c in by if c not in row]:
                    raise ToolError(f"a row has no {odd[0]}, by which it is to be found")
                rest = [db.name([k]) for k in row if k not in by]
                if db.quote == "`":
                    text += " ON DUPLICATE KEY UPDATE " + ", ".join(f"{n} = VALUES({n})" for n in rest or [db.name([by[0]])])
                else:
                    text += f" ON CONFLICT ({', '.join(db.name([c]) for c in by)}) DO " + (
                        "UPDATE SET " + ", ".join(f"{n} = EXCLUDED.{n}" for n in rest) if rest else "NOTHING")
            elif a.get("skip"):
                text = text.replace("INSERT INTO", "INSERT IGNORE INTO", 1) if db.quote == "`" else text + " ON CONFLICT DO NOTHING"
            got, _ = db.run(text + (" RETURNING *" if db.returning else ""), row.values())
            out += got if db.returning else [row]
    return out


@does("sql.change")
def change_sql(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    row = _list(a["row"])[0]
    with _sql(api) as db:
        where, values = _where(db, a)
        if not where:
            raise ToolError("say which rows are to be changed (where)")
        text = f"UPDATE {db.name(a['table'])} SET {', '.join(f'{db.name([k])} = {AT}' for k in row)}{where}"
        got, count = db.run(text + (" RETURNING *" if db.returning else ""), [*row.values(), *values])
    return got if db.returning else [{**row, "changed": count}]


@does("sql.remove")
def remove_sql(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    with _sql(api) as db:
        where, values = _where(db, a)
        if not where and not a.get("every"):
            raise ToolError("say which rows go (where), or that every one does (every)")
        got, count = db.run(f"DELETE FROM {db.name(a['table'])}{where}" + (" RETURNING *" if db.returning else ""), values)
    return got if db.returning else [{"removed": count}]


# -- a database behind the interface of Supabase (PostgREST) ---------------------------------------------------------------------------------
_RESTS = {"=": "eq", "!=": "neq", "<": "lt", "<=": "lte", ">": "gt", ">=": "gte", "like": "like", "ilike": "ilike"}


def _rest(a: dict[str, Any]) -> list[dict[str, Any]]:
    """The conditions as the service takes them in an address: ``status=eq.new``."""
    asked = []
    for name, asks, value in conditions(a.get("where")):
        if asks in ("empty", "filled") or value is None and asks in ("=", "!="):
            asked.append((name, "not.is.null" if asks in ("filled", "!=") else "is.null"))
        elif asks in ("true", "false") or isinstance(value, bool):
            asked.append((name, f"{'not.' if asks == '!=' else ''}is.{asks if asks in ('true', 'false') else str(value).lower()}"))
        elif asks in ("has", "starts", "ends"):
            asked.append((name, f"ilike.{'' if asks == 'starts' else '*'}{as_text(value)}{'' if asks == 'ends' else '*'}"))
        else:
            asked.append((name, f"{_RESTS[asks]}.{as_text(value).replace('%', '*') if 'like' in asks else as_text(value)}"))
    if a.get("any") and len(asked) > 1:
        def quoted(said: str) -> str:
            head, _, v = said.partition(".") if not said.startswith("not.") else (said, "", "")
            return said if not v or not re.search(r'[,()"\\:.\s]', v) else head + '."' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
        asked = [("or", "(" + ",".join(f"{n}.{quoted(v)}" for n, v in asked) + ")")]
    more = [{"name": k, "value": v} for k, v in urllib.parse.parse_qsl(str(a.get("filter") or "").lstrip("?"), keep_blank_values=True)]
    return [{"name": n, "value": v} for n, v in asked] + more


def _rest_table(a: dict[str, Any]) -> str:
    return "/" + urllib.parse.quote(str(a["table"]), safe="")


@does("rest.find")
def find_rest(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    most = None if a.get("all") else int(a.get("limit") or LIMIT)
    query = [{"name": "select", "value": ",".join(a["columns"]) if a.get("columns") else "*"}, *_rest(a)]
    if a.get("order"):
        query.append({"name": "order", "value": f"{a['order']}.{'desc' if a.get('down') else 'asc'}"})
    out: list[dict[str, Any]] = []
    while True:
        size = 1000 if most is None else min(1000, most - len(out))
        got = api.send(f"GET {_rest_table(a)}", query=[*query, {"name": "limit", "value": size}, {"name": "offset", "value": len(out)}])
        out += got
        if len(got) < size or most is not None and len(out) >= most:
            return out


_BACK = {"Prefer": "return=representation"}


def _sent(api: Api, a: dict[str, Any], query: dict[str, Any], prefer: str, repeat: bool) -> list[dict[str, Any]]:
    """Rows that go in one request. Where not every row has every column, the service is told so: the others get their usual
    value, and not nothing."""
    rows = _list(a["rows"])
    if not rows:
        return []
    names = list(dict.fromkeys(k for r in rows for k in r))
    if any(len(r) != len(names) for r in rows):
        query, prefer = {**query, "columns": ",".join('"' + n.replace('"', '\\"') + '"' for n in names)}, prefer + ",missing=default"
    return _list(api.send(f"POST {_rest_table(a)}", json=rows, query=query, headers={"Prefer": prefer}, repeat=repeat))


@does("rest.add")
def add_rest(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    return _sent(api, a, {}, "return=representation", False)


@does("rest.put")
def put_rest(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    return _sent(api, a, {"on_conflict": ",".join(map(str, a["by"]))} if a.get("by") else {}, "resolution=merge-duplicates,return=representation", True)


@does("rest.change")
def change_rest(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    if not (asked := _rest(a)):
        raise ToolError("say which rows are to be changed (where)")
    return _list(api.send(f"PATCH {_rest_table(a)}", json=_list(a["row"])[0], query=asked, headers=_BACK, repeat=True))


@does("rest.remove")
def remove_rest(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    if not (asked := _rest(a)):
        raise ToolError("say which rows go (where)")
    return _list(api.send(f"DELETE {_rest_table(a)}", query=asked, headers=_BACK, repeat=True))


# -- Redis ----------------------------------------------------------------------------------------------------------------------------------
class Redis:
    """A line to a server of Redis: a command goes as a list of texts, an answer comes back (RESP)."""

    def __init__(self, api: Api) -> None:
        v = api.signed.values
        host, port = v.get("host") or "localhost", int(v.get("port") or 6379)
        try:
            line = socket.create_connection((host, port), timeout=30)
            if v.get("ssl") and str(v["ssl"]).lower() not in ("false", "no", "disable"):
                line = ssl.create_default_context().wrap_socket(line, server_hostname=host)
        except OSError as exc:
            raise ToolError(f"Redis at {host}:{port} cannot be reached: {exc}") from None
        self.line, self.came, self.where = line, line.makefile("rb"), f"{host}:{port}"
        try:
            if v.get("password"):
                self.ask("AUTH", *([v["user"]] if v.get("user") else []), v["password"])
            if str(v.get("database") or "0") != "0":
                self.ask("SELECT", v["database"])
        except ToolError:
            self.close()
            raise

    def ask(self, *words: Any) -> Any:
        parts = [w if isinstance(w, bytes) else as_text(w).encode("utf-8") for w in words]
        try:
            self.line.sendall(b"*%d\r\n" % len(parts) + b"".join(b"$%d\r\n%s\r\n" % (len(p), p) for p in parts))
            return self._read()
        except OSError as exc:
            raise Unsure(f"Redis at {self.where} gave no answer: {exc}. Whether {words[0]} was done is not known") from None

    def _read(self) -> Any:
        head = self.came.readline()
        if not head.endswith(b"\r\n"):
            raise OSError("the line broke off")
        kind, said = head[:1], head[1:-2]
        if kind == b"-":
            raise ToolError(f"Redis: {said.decode('utf-8', 'replace')}")
        if kind == b":":
            return int(said)
        if kind == b"$":
            size = int(said)
            return None if size < 0 else self.came.read(size + 2)[:-2].decode("utf-8", "replace")
        if kind == b"*":
            return None if int(said) < 0 else [self._read() for _ in range(int(said))]
        return said.decode("utf-8", "replace")

    def close(self) -> None:
        self.came.close()  # (the line stays open as long as this does)
        self.line.close()

    def __enter__(self) -> "Redis":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def _pairs(found: list[Any]) -> dict[str, Any]:
    return dict(zip(found[::2], found[1::2]))


@does("redis.check")
def check_redis(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    with Redis(api) as line:
        line.ask("PING")
        return {"who": line.where}


@does("redis.get")
def redis_get(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    """What a key holds, of whatever kind it is: a text, a list, a record, a set."""
    into = str(a.get("into") or "value")
    with Redis(api) as r:
        kind = str(a.get("kind") or "")
        kind = kind if kind and kind != "auto" else r.ask("TYPE", a["key"])
        value = r.ask("GET", a["key"]) if kind in ("string", "text") else r.ask("LRANGE", a["key"], 0, -1) if kind == "list" else \
            _pairs(r.ask("HGETALL", a["key"])) if kind in ("hash", "record") else r.ask("SMEMBERS", a["key"]) if kind in ("set", "sets") else \
            r.ask("ZRANGE", a["key"], 0, -1) if kind == "zset" else None
    return {into: value}


@does("redis.set")
def redis_set(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    value, key = a.get("value"), a["key"]
    kind = {"string": "text", "hash": "record", "sets": "set", "auto": ""}.get(str(a.get("kind") or ""), str(a.get("kind") or ""))
    if kind in ("record", "list", "set") and isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ToolError(f"the value is to be a {kind}, not {clip(value, 80)!r}") from None
    kind = kind or ("record" if isinstance(value, dict) else "list" if isinstance(value, list) else "text")
    with Redis(api) as r:
        if kind == "text":
            r.ask("SET", key, as_text(value if value is not None else ""), *(["EX", int(a["lasts"])] if a.get("lasts") else []))
        else:
            items = [x for k, v in value.items() for x in (k, v)] if isinstance(value, dict) else list(value or [])
            r.ask("MULTI")
            r.ask("DEL", key)
            if items:
                r.ask({"record": "HSET", "list": "RPUSH", "set": "SADD"}[kind], key, *items)
            if a.get("lasts"):
                r.ask("EXPIRE", key, int(a["lasts"]))
            r.ask("EXEC")
    return {"key": key}


@does("redis.delete")
def redis_delete(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    with Redis(api) as r:
        return {"key": a["key"], "deleted": r.ask("DEL", *(a["key"] if isinstance(a["key"], list) else [a["key"]]))}


@does("redis.count")
def redis_count(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    with Redis(api) as r:
        value = r.ask("INCRBY", a["key"], int(a.get("by") or 1))
        if a.get("lasts"):
            r.ask("EXPIRE", a["key"], int(a["lasts"]))
    return {a["key"]: value}


@does("redis.push")
def redis_push(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    with Redis(api) as r:
        return {"list": a["key"], "length": r.ask("LPUSH" if a.get("first") else "RPUSH", a["key"], as_text(a["value"]))}


@does("redis.pop")
def redis_pop(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    with Redis(api) as r:
        value = r.ask("RPOP" if a.get("last") else "LPOP", a["key"])
    try:
        made = json.loads(value) if isinstance(value, str) and value.lstrip()[:1] in ("{", "[") else value
    except ValueError:
        made = value
    return {str(a.get("into") or "value"): made}


@does("redis.keys")
def redis_keys(api: Api, a: dict[str, Any]) -> list[dict[str, Any]]:
    out: list[str] = []
    with Redis(api) as r:
        at: Any = "0"
        while True:
            at, found = r.ask("SCAN", at, "MATCH", a.get("pattern") or "*", "COUNT", 500)
            out += found
            if str(at) == "0" or len(out) >= 10_000:
                return [{"key": k} for k in dict.fromkeys(out)]


@does("redis.tell")
def redis_tell(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    with Redis(api) as r:
        return {"channel": a["channel"], "heard": r.ask("PUBLISH", a["channel"], as_text(a["value"]))}


@does("redis.do")
def redis_do(api: Api, a: dict[str, Any]) -> dict[str, Any]:
    """Any command, for what is not described."""
    words = a["words"] if isinstance(a["words"], list) else str(a["words"]).split()
    with Redis(api) as r:
        return {"answer": r.ask(*words)}
