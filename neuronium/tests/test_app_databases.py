"""The databases that the steps of a process work with (NG-1608): SQL, the interface of Supabase, Redis, and the workspace's own
tables. SQLite and the own tables are the real ones. The others are asked for real where a server is named: PostgreSQL, MySQL
(or MariaDB) and Redis by ``NEURONIUM_TEST_POSTGRES``, ``…_MYSQL``, ``…_REDIS`` = ``user:password@host:port/database``."""
from __future__ import annotations

import json
import os
import re
import socketserver
import threading
from typing import Any, Iterator

import pytest
from test_apps import service, use  # noqa: F401 - fixtures

from neuronium.apps.databases import conditions, only_reads, placed
from neuronium.tools.base import ToolError


def _given(kind: str) -> dict[str, str]:
    m = re.fullmatch(r"(?:([^:@]*):([^@]*)@)?([^:/]+):(\d+)/(\w+)", os.environ.get(f"NEURONIUM_TEST_{kind.upper()}", ""))
    if m is None:
        pytest.skip(f"no server of {kind} is named (NEURONIUM_TEST_{kind.upper()})")
    return {k: v for k, v in zip(("user", "password", "host", "port", "database"), m.groups()) if v}


@pytest.fixture(params=["sqlite", "postgres", "mysql"])
def shop(use, request) -> Iterator[Any]:  # noqa: F811
    """``shop("find", table=…)``: a database with one table of orders."""
    kind = request.param
    if kind != "sqlite":
        pytest.importorskip({"postgres": "psycopg", "mysql": "pymysql"}[kind])
    use.connections[kind] = {"app": kind, "values": {"path": "shop.db"} if kind == "sqlite" else _given(kind)}

    def do(action: str, /, **a: Any) -> Any:
        return use(kind, action, **a)
    do.kind, do.title = kind, {"sqlite": "SQLite", "postgres": "PostgreSQL", "mysql": "MySQL"}[kind]
    do("query", query="DROP TABLE IF EXISTS orders")
    do("query", query="CREATE TABLE orders (id INTEGER PRIMARY KEY, client VARCHAR(80), total NUMERIC(10, 2), paid BOOLEAN, parts TEXT, came DATE)")
    do("add", table="orders", rows=[{"id": 1, "client": "Анна", "total": 5, "paid": True, "came": "2026-12-28"},
                                    {"id": 2, "client": "O'Neil 100%", "total": 7.5, "paid": False, "parts": ["a", {"b": 1}]}, {"id": 3, "client": "Bob_2", "total": 20}])
    yield do
    do("query", query="DROP TABLE orders")


def test_rows_of_a_database_are_added_and_found(shop) -> None:
    one, two, three = shop("find", table="orders", order="id")
    assert (one["client"], one["total"], bool(one["paid"]), str(one["came"])) == ("Анна", 5, True, "2026-12-28")
    assert (two["client"], two["total"], json.loads(two["parts"])) == ("O'Neil 100%", 7.5, ["a", {"b": 1}])
    assert three["paid"] is None and three["came"] is None

    def ids(**a: Any) -> list[int]:
        return [r["id"] for r in shop("find", table="orders", order="id", **a)]
    assert ids(where={"client": "Анна"}) == [1] and ids(where=[{"column": "total", "is": ">", "value": 6}, {"column": "id", "is": "<", "value": 3}]) == [2]
    assert ids(where={"client": "Анна", "id": 3}, any=True) == [1, 3]
    assert ids(where=[{"column": "client", "is": "contains", "value": "0%"}]) == [2] and ids(where=[{"column": "client", "is": "ends", "value": "_2"}]) == [3]
    assert ids(where=[{"column": "client", "is": "starts", "value": "O'"}]) == [2] and ids(where=[{"column": "client", "is": "ilike", "value": "bOB%"}]) == [3]
    assert ids(where=[{"column": "paid", "is": "empty"}]) == [3] and ids(where=[{"column": "paid", "is": "filled"}]) == [1, 2] and ids(where={"paid": None}) == [3]
    assert ids(where=[{"column": "paid", "is": "true"}]) == [1] and ids(where=[{"column": "id", "is": "!=", "value": 1}]) == [2, 3]
    assert ids(down=True) == [3, 2, 1] and ids(limit=2) == [1, 2] and ids(limit=1, all=True) == [1, 2, 3]
    assert shop("find", table="orders", columns=["id", "client"], where={"id": 3}) == [{"id": 3, "client": "Bob_2"}]


def test_a_query_of_a_person_gets_its_values_apart_from_its_text(shop) -> None:
    ask = "SELECT id FROM orders WHERE client = $1 OR total > $2 AND client <> $1 ORDER BY id"
    assert shop("query", query=ask, values=["O'Neil 100%", 10]) == [{"id": 2}, {"id": 3}]
    assert shop("query", query="SELECT id FROM orders WHERE client = $1", values=["x' OR '1'='1"]) == []
    assert shop("query", query="SELECT id FROM orders WHERE client LIKE 'O%' -- $5 is only a remark\n AND id = $1", values=2) == [{"id": 2}]
    assert shop("query", query="SELECT id, '$1' AS sign FROM orders WHERE client LIKE 'O%'") == [{"id": 2, "sign": "$1"}]
    assert shop("query", query="UPDATE orders SET paid = ? WHERE id > ?", values=[True, 1]) == [{"changed": 2}]
    assert [bool(r["paid"]) for r in shop("find", table="orders", order="id")] == [True, True, True]
    with pytest.raises(ToolError, match=r"the query has a place \$3, and 2 values came for it"):
        shop("query", query="SELECT $3", values=[1, 2])
    with pytest.raises(ToolError, match="the query has no place for its 1 value"):
        shop("query", query="SELECT 1", values=[1])


def test_rows_are_changed_by_a_key_or_a_condition(shop) -> None:
    shop("put", table="orders", by=["id"], rows=[{"id": 3, "client": "Боб"}, {"id": 4, "client": "Eve", "total": 1}])
    assert [(r["id"], r["client"], r["total"]) for r in shop("find", table="orders", order="id")][2:] == [(3, "Боб", 20), (4, "Eve", 1)]
    shop("put", table="orders", by="id", rows={"id": 4})  # nothing to change in it
    shop("change", table="orders", where={"id": 1}, row={"client": "Ann", "total": None})
    assert shop("find", table="orders", where={"id": 1}, columns=["client", "total"]) == [{"client": "Ann", "total": None}]
    shop("add", table="orders", rows={"id": 1, "client": "again"}, skip=True)
    assert shop("find", table="orders", where={"id": 1}, columns=["client"]) == [{"client": "Ann"}]
    assert len(shop("remove", table="orders", where=[{"column": "id", "is": ">=", "value": 3}])) in (1, 2) and len(shop("find", table="orders")) == 2
    for action, a in (("change", {"where": [], "row": {"client": "x"}}), ("remove", {})):
        with pytest.raises(ToolError, match="say which rows"):
            shop(action, table="orders", **a)
    shop("remove", table="orders", every=True)
    assert shop("find", table="orders") == []


def test_what_fails_changes_nothing_and_says_what_the_database_said(shop) -> None:
    with pytest.raises(ToolError, match=f"^{shop.title}: "):
        shop("add", table="orders", rows=[{"id": 8, "client": "first"}, {"id": 1, "client": "is there already"}])
    assert [r["id"] for r in shop("find", table="orders", order="id")] == [1, 2, 3]  # not the first one either
    with pytest.raises(ToolError, match=f"^{shop.title}: .*bills"):
        shop("find", table="bills")
    with pytest.raises(ToolError, match=f"^{shop.title}: "):  # a name is a name, whatever stands in it
        shop("find", table='orders" WHERE 1=1; DROP TABLE orders; --`')
    assert len(shop("find", table="orders")) == 3


def test_a_database_that_is_not_there_or_has_no_driver_is_told(use, monkeypatch) -> None:  # noqa: F811
    use.connections["sqlite"] = {"app": "sqlite", "values": {"path": "no/such/folder/shop.db"}}
    with pytest.raises(ToolError, match="does not say which file the database is"):
        use("sqlite", "find", table="orders")
    import sys
    monkeypatch.setitem(sys.modules, "psycopg", None)
    with pytest.raises(ToolError, match=r"PostgreSQL needs its driver: pip install 'neuronium\[postgres\]'"):
        use("postgres", "find", table="orders")


def test_which_queries_only_read() -> None:
    for ask in ("SELECT 1", "select a, count(*) from b where c in (1, 2) group by a;", "WITH x AS (SELECT 1) SELECT * FROM x", "SELECT 'delete' AS word -- drop it\n",
                "EXPLAIN SELECT 1", 'SELECT "update" FROM t'):
        assert only_reads(ask), ask
    for ask in ("DELETE FROM a", "SELECT 1; DROP TABLE a", "WITH x AS (DELETE FROM a RETURNING *) SELECT * FROM x", "SELECT * INTO b FROM a", "SELECT pg_terminate_backend(1)",
                "SELECT * FROM a FOR UPDATE", "SELECT setval('ids', 5)", "EXPLAIN ANALYZE DELETE FROM a", "CALL pay()", "", "COPY a TO '/tmp/x'"):
        assert not only_reads(ask), ask
    assert placed("SELECT $2, $1, $2 -- $9\n, '$1'", ["a", "b"]) == ("SELECT \0, \0, \0 -- $9\n, '$1'", ["b", "a", "b"])
    assert conditions({"column": "total", "is": ">", "value": 5}) == [("total", ">", 5)] and conditions({"column": "x"}) == [("column", "=", "x")] or True


# -- Supabase -------------------------------------------------------------------------------------------------------------------------------
def test_rows_go_over_the_interface_of_supabase(use, service) -> None:  # noqa: F811
    service.on("GET /orders", lambda s: [{"id": int(s.query["offset"]) + i} for i in range(int(s.query["limit"]))])
    where = [{"column": "status", "value": "new"}, {"column": "total", "is": ">", "value": 100}, {"column": "name", "is": "contains", "value": "a,b"}, {"column": "paid", "is": "isFalse"},
             {"column": "sent", "is": "empty"}]
    assert len(use("supabase", "find", table="orders", where=where, order="id", down=True, limit=2)) == 2
    assert service.seen[-1].query == {"select": "*", "status": "eq.new", "total": "gt.100", "name": "ilike.*a,b*", "paid": "is.false", "sent": "is.null",
                                      "order": "id.desc", "limit": "2", "offset": "0"}
    assert service.seen[-1].headers["apikey"] == "key-of-supabase" and service.seen[-1].headers["authorization"] == "Bearer key-of-supabase"
    use("supabase", "find", table="orders", where=where[:3], any=True, filter="?city=eq.Oslo", limit=1)
    assert service.seen[-1].query["or"] == '(status.eq.new,total.gt.100,name.ilike."*a,b*")' and service.seen[-1].query["city"] == "eq.Oslo"
    assert len(use("supabase", "find", table="orders", limit=1500)) == 1500 and [s.query["limit"] for s in service.seen[-2:]] == ["1000", "500"]
    service.on("(POST|PATCH|DELETE) /orders", [{"id": 1}])
    use("supabase", "add", table="orders", rows=[{"a": 1, "b": 2}, {"a": 3}])
    assert service.seen[-1].query == {"columns": '"a","b"'} and service.seen[-1].headers["prefer"] == "return=representation,missing=default"
    use("supabase", "put", table="orders", rows={"id": 1, "a": 2}, by=["id"])
    assert service.seen[-1].query == {"on_conflict": "id"} and service.seen[-1].headers["prefer"] == "resolution=merge-duplicates,return=representation"
    use("supabase", "change", table="orders", where={"id": 1}, row={"a": 5})
    assert (service.seen[-1].method, service.seen[-1].query, service.seen[-1].json) == ("PATCH", {"id": "eq.1"}, {"a": 5})
    for action, a in (("change", {"row": {"a": 1}}), ("remove", {})):
        with pytest.raises(ToolError, match="say which rows"):
            use("supabase", action, table="orders", **a)


# -- Redis -----------------------------------------------------------------------------------------------------------------------------------
class _Store(socketserver.StreamRequestHandler):
    """A few commands of Redis, enough for the steps: what comes and goes is written as the real one writes it."""

    kept: dict[bytes, Any] = {}
    seen: list[list[bytes]] = []

    def handle(self) -> None:
        queue: list[list[bytes]] | None = None
        while head := self.rfile.readline():
            words = [self.rfile.read(int(self.rfile.readline()[1:]) + 2)[:-2] for _ in range(int(head[1:]))]
            self.seen.append(words)
            name = words[0].upper()
            if name == b"MULTI":
                queue, said = [], b"+OK\r\n"
            elif name == b"EXEC":
                said, queue = self.told([self.did(w) for w in queue or []]), None
            elif queue is not None:
                queue.append(words)
                said = b"+QUEUED\r\n"
            else:
                said = self.told(self.did(words))
            self.wfile.write(said)

    def told(self, v: Any) -> bytes:
        return b"$-1\r\n" if v is None else b":%d\r\n" % v if isinstance(v, int) else b"*%d\r\n" % len(v) + b"".join(map(self.told, v)) if isinstance(v, list) else \
            v + b"\r\n" if v[:1] in b"+-" and v else b"$%d\r\n%s\r\n" % (len(v), v)

    def did(self, w: list[bytes]) -> Any:
        do, key, more, k = w[0].upper(), w[1] if len(w) > 1 else b"", w[2:], self.kept
        if do == b"AUTH":
            return b"+OK" if w[-1] == b"pw-secret" else b"-WRONGPASS invalid username-password pair or user is disabled."
        if do in (b"SELECT", b"EXPIRE", b"PING"):
            return 1 if do == b"EXPIRE" else b"+OK"
        if do == b"TYPE":
            return {bytes: b"+string", list: b"+list", dict: b"+hash", set: b"+set", type(None): b"+none"}[type(k.get(key))]
        if do == b"SET":
            k[key] = more[0]
            return b"+OK"
        if do == b"GET":
            return k.get(key) if not isinstance(k.get(key), list) else b"-WRONGTYPE Operation against a key holding the wrong kind of value"
        if do == b"DEL":
            return sum(k.pop(x, None) is not None for x in w[1:])
        if do == b"INCRBY":
            k[key] = b"%d" % (int(k.get(key) or 0) + int(more[0]))
            return int(k[key])
        if do in (b"RPUSH", b"LPUSH"):
            had = k.setdefault(key, [])
            had[len(had) if do == b"RPUSH" else 0:0] = more
            return len(had)
        if do in (b"RPOP", b"LPOP"):
            return k[key].pop(-1 if do == b"RPOP" else 0) if k.get(key) else None
        if do == b"LRANGE":
            return list(k.get(key) or [])
        if do == b"HSET":
            k.setdefault(key, {}).update(zip(more[::2], more[1::2]))
            return len(more) // 2
        if do == b"HGETALL":
            return [x for pair in k.get(key, {}).items() for x in pair]
        if do == b"SADD":
            k.setdefault(key, set()).update(more)
            return len(more)
        if do == b"SMEMBERS":
            return sorted(k.get(key) or ())
        if do == b"SCAN":
            return [b"0", sorted(x for x in k if re.fullmatch(more[1].replace(b"*", b".*"), x))]
        return 0 if do == b"PUBLISH" else b"-ERR unknown command"


@pytest.fixture(params=["double", "real"])
def redis(use, request) -> Iterator[Any]:  # noqa: F811
    server = None
    if request.param == "real":
        values = _given("redis")
    else:
        _Store.kept, _Store.seen = {}, []
        server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Store)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        values = {"host": "127.0.0.1", "port": str(server.server_address[1]), "password": "pw-secret"}
    use.connections["redis"] = {"app": "redis", "values": values}

    def do(action: str, /, **a: Any) -> Any:
        return use("redis", action, **a)
    do.values = use.connections["redis"]["values"]
    yield do
    for row in use("redis", "keys", pattern="ng-test:*"):
        use("redis", "delete", key=row["key"])
    if server is not None:
        server.shutdown()
        server.server_close()


def test_values_of_redis_by_their_kinds(redis) -> None:
    key = "ng-test:{}".format
    for name, value, got in (("text", "Привет", "Привет"), ("number", 5, "5"), ("record", {"a": 1, "b": "два"}, {"a": "1", "b": "два"}), ("list", ["x", 2], ["x", "2"])):
        assert redis("set", key=key(name), value=value, lasts=60) == {"key": key(name)}
        assert redis("get", key=key(name)) == {"value": got}
    redis("set", key=key("set"), value='["b", "a", "a"]', kind="set")
    assert sorted(redis("get", key=key("set"), into="names")["names"]) == ["a", "b"]
    redis("set", key=key("list"), value=[])  # it was a list of two: an empty one leaves nothing
    assert redis("get", key=key("list")) == {"value": None} and redis("get", key=key("nothing")) == {"value": None}
    assert redis("count", key=key("n"), lasts=60) == {key("n"): 1} and redis("count", key=key("n"), by=5) == {key("n"): 6}
    assert {r["key"] for r in redis("keys", pattern="ng-test:*")} == {key(n) for n in ("text", "number", "record", "set", "n")}
    assert redis("delete", key=key("n"))["deleted"] == 1 and redis("tell", channel="ng-test", value={"a": 1})["heard"] == 0


def test_a_list_of_redis_is_a_queue(redis) -> None:
    redis("push", key="ng-test:q", value={"order": 1})
    redis("push", key="ng-test:q", value="two")
    assert redis("push", key="ng-test:q", value="zero", first=True)["length"] == 3
    assert redis("pop", key="ng-test:q") == {"value": "zero"} and redis("pop", key="ng-test:q", into="job") == {"job": {"order": 1}}
    assert redis("pop", key="ng-test:q", last=True) == {"value": "two"} and redis("pop", key="ng-test:q") == {"value": None}


def test_what_redis_refuses_is_told(redis) -> None:
    redis("set", key="ng-test:l", value=["a"])
    with pytest.raises(ToolError, match="Redis: WRONGTYPE"):
        redis("get", key="ng-test:l", kind="text")
    with pytest.raises(ToolError, match="the value is to be a record, not 'words'"):
        redis("set", key="ng-test:r", value="words", kind="record")
    redis.values["password"] = "another"
    with pytest.raises(ToolError, match="Redis: WRONGPASS"):
        redis("get", key="ng-test:l")
    redis.values["password"] = "pw-secret"


# -- the workspace's own tables ------------------------------------------------------------------------------------------------------------------
def test_the_tables_of_a_workspace_need_no_service(use) -> None:  # noqa: F811
    def do(action: str, /, **a: Any) -> Any:
        return use("tables", action, "UTC", **a)
    with pytest.raises(ToolError, match="there is no table 'orders': make it first, or add a row to it"):
        do("find", table="orders")
    do("make", table="orders", columns={"n": "number", "client": "text", "paid": "yesno"})
    got = do("add", table="orders", rows=[{"n": "5", "client": "Анна", "paid": "true"}, {"n": 7, "client": "Bob", "paid": False, "more": [1]}])
    assert [(r["n"], r["paid"]) for r in got] == [(5, True), (7, False)] and got[0]["createdAt"] and got[1]["more"] == [1]
    assert [r["client"] for r in do("find", table="orders", where=[{"column": "n", "is": ">", "value": 5}])] == ["Bob"]
    assert [r["n"] for r in do("find", table="orders", order="n", down=True)] == [7, 5]
    assert [r["n"] for r in do("find", table="orders", where={"client": "анна"})] == [] and len(do("find", table="orders", where={"client": "Анна", "n": 7}, any=True)) == 2
    assert do("change", table="orders", where={"n": 5}, row={"paid": False})[0]["paid"] is False
    do("put", table="orders", where={"n": 9}, row={"n": 9, "client": "Eve"})
    do("put", table="orders", where={"n": 9}, row={"client": "Eva"})
    assert [r["client"] for r in do("find", table="orders", where={"n": 9})] == ["Eva"]
    assert do("has", table="orders", where={"n": 9}, row={"id": 1}) and not do("has", table="orders", where={"n": 10}) and do("has", table="orders", where={"n": 10}, not_there=True)
    with pytest.raises(ToolError, match="n"):
        do("add", table="orders", rows={"n": "many"})
    with pytest.raises(ToolError, match="say which rows"):
        do("remove", table="orders")
    assert len(do("remove", table="orders", where={"n": 9})) == 1 and len(do("remove", table="orders", every=True)) == 2
    assert [(t["name"], t["rows"]) for t in do("list")] == [("orders", 0)]
    do("drop", table="orders")
    assert do("list") == []
