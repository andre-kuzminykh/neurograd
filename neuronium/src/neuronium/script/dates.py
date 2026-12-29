"""Dates of the formula language: ``Date`` as in the browser, ``DateTime`` and ``Duration`` with the arithmetic people
need (plus three days, the start of the month, the difference in hours), and how dates and numbers are written in a
country."""
from __future__ import annotations

import calendar
import math
import re
from datetime import date, datetime, timedelta, timezone, tzinfo
from functools import lru_cache
from typing import Any

from .countries import (ASKED, CLOCK, DAYS, country, date_text, month_alone, names, number_text, options, tag_of,
                        zone_text)
from .values import Native, Thing, error, norm, nullish, to_num, to_str, truthy, undefined

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
MAX_MS = 8.64e15


# -- zones -------------------------------------------------------------------------------------------------------------
@lru_cache(maxsize=256)
def zone_of(name: str) -> tzinfo | None:
    """The zone of a name (``Europe/Rome``, ``utc``, ``UTC+3``, ``+03:00``), the computer's own for an empty one."""
    low = name.strip().lower()
    if low in ("utc", "z", "gmt", "etc/utc"):
        return timezone.utc
    if low in ("", "local", "system", "default"):
        return None
    m = re.fullmatch(r"(?:utc|gmt)?([+-])(\d{1,2})(?::?(\d{2}))?", low)
    if m:
        off = timedelta(hours=int(m.group(2)), minutes=int(m.group(3) or 0))
        return timezone(-off if m.group(1) == "-" else off)
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(name.strip())
    except Exception:
        raise error("Error", f"the time zone {name!r} is not known here") from None


def local(ms: Any, zone: str) -> datetime:
    """A moment on the clock of a zone."""
    try:
        moment = EPOCH + timedelta(milliseconds=ms)
        tz = zone_of(zone)
        return moment.astimezone(tz)
    except (OverflowError, ValueError, OSError):
        raise error("RangeError", "Invalid time value") from None


def ms_of(moment: datetime, zone: str) -> int:
    """The moment a clock of a zone shows this."""
    if moment.tzinfo is None:
        tz = zone_of(zone)
        moment = moment.astimezone() if tz is None else moment.replace(tzinfo=tz)
    delta = moment - EPOCH
    return delta.days * 86_400_000 + delta.seconds * 1000 + delta.microseconds // 1000


def wall(y: int, mo: int, d: int, h: int = 0, mi: int = 0, s: int = 0, ms: int = 0) -> datetime:
    """A time on a clock from parts that may run over: month 13 is January of the next year, day 0 the last of the month
    before."""
    y, mo = y + (mo - 1) // 12, (mo - 1) % 12 + 1
    if not 1 <= y <= 9998:
        raise error("RangeError", "Invalid time value")
    return datetime(y, mo, 1) + timedelta(days=d - 1, hours=h, minutes=mi, seconds=s, milliseconds=ms)


MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
_ISO = re.compile(r"([+-]\d{6}|\d{4})(?:-?(\d{2})(?:-?(\d{2}))?|-?W(\d{2})(?:-?(\d))?|-?(\d{3}))?"
                  r"(?:[T ](\d{2})(?::?(\d{2})(?::?(\d{2})(?:[.,](\d{1,9}))?)?)?)?"
                  r"\s*(Z|[+-]\d{2}(?::?\d{2})?)?(?:\[([\w/+\-]+)\])?", re.I)


def _iso(text: str) -> tuple[datetime, str, bool] | None:
    """A date in the ISO form: what the clock showed, the offset written with it, and whether it had a time."""
    m = _ISO.fullmatch(text.strip())
    if not m or re.fullmatch(r"\d{5,}", text.strip()) and len(text.strip()) not in (6, 7, 8):
        return None
    y, mo, d, week, wd, ordinal, h, mi, s, frac, off, _ = m.groups()
    try:
        if week:
            day = datetime.combine(date.fromisocalendar(int(y), int(week), int(wd or 1)), datetime.min.time())
        elif ordinal:
            day = datetime(int(y), 1, 1) + timedelta(days=int(ordinal) - 1)
        else:
            day = datetime(int(y), int(mo or 1), int(d or 1))
        more = int(h or 0) == 24
        day = day.replace(hour=0 if more else int(h or 0), minute=int(mi or 0), second=int(s or 0),
                          microsecond=int((frac or "0").ljust(6, "0")[:3]) * 1000)
        return day + timedelta(days=more), off or "", h is not None
    except ValueError:
        return None


def _offset(text: str) -> tzinfo:
    return timezone.utc if text.upper() == "Z" else zone_of(text) or timezone.utc


def read_ms(text: str, zone: str) -> Any:
    """``Date.parse``: the ISO form, and the usual other ones (``12/27/2026 3:04 PM``, ``Dec 27, 2026``)."""
    text = text.strip()
    got = _iso(text) if re.match(r"[+-]?\d{4}", text) and re.match(r"[+-]?\d{4,6}(?:-\d{2}(?:-\d{2})?)?(?:[T ]|$)",
                                                                   text) else None
    if got:
        day, off, timed = got
        return ms_of(day.replace(tzinfo=_offset(off)), zone) if off else ms_of(day, "utc" if not timed else zone)
    if m := re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", text):  # the 30th of February is the 2nd of March
        y, mo, day = (int(x) for x in m.groups())
        return ms_of(wall(y, mo, day), "utc") if 1 <= mo <= 12 and 1 <= day <= 31 else math.nan
    rest = re.sub(r"\([^)]*\)", " ", text)
    m = re.search(r"(\d{1,2}):(\d{2})(?::(\d{2})(?:[.:](\d{1,3}))?)?\s*([ap])?\.?(?:m\b)?\.?", rest, re.I)
    h = mi = s = ms = 0
    if m:
        h, mi, s, ms = int(m.group(1)), int(m.group(2)), int(m.group(3) or 0), int((m.group(4) or "0").ljust(3, "0"))
        half = (m.group(5) or "").lower()
        h = h % 12 + 12 if half == "p" else h % 12 if half == "a" else h
        rest = rest[: m.start()] + " " + rest[m.end():]
    off = re.search(r"(?:\b(?:GMT|UTC|Z)\b\s*)?([+-]\d{2}:?\d{2})\b|\b(GMT|UTC|Z)\b", rest, re.I) if m else None
    if off:
        rest = rest[: off.start()] + " " + rest[off.end():]
    if d := re.search(r"\b(\d{1,4})[/.\-](\d{1,2})[/.\-](\d{1,4})\b", rest):
        a, b, c = (int(x) for x in d.groups())
        y, mo, day = (a, b, c) if a > 31 else (c, a, b)
    else:
        word = re.search(r"\b([A-Za-z]{3,})\b\.?", re.sub(r"\b(?:mon|tue|wed|thu|fri|sat|sun)[a-z]*\b", " ", rest,
                                                          flags=re.I))
        name = word.group(1)[:3].lower() if word else ""
        numbers = [int(x) for x in re.findall(r"\d+", rest)]
        if name not in MONTHS or not numbers:
            return math.nan
        mo = MONTHS.index(name) + 1
        y = next((n for n in numbers if n > 31), 2001)
        day = next((n for n in numbers if n <= 31), 1)
    if y < 100:
        y += 2000 if y < 50 else 1900
    if not (1 <= mo <= 12 and 1 <= day <= 31 and h < 25 and mi < 60 and s < 60):
        return math.nan
    made = wall(y, mo, day, h, mi, s, ms)
    if off:
        return ms_of(made.replace(tzinfo=_offset(off.group(1) or "Z")), zone)
    return ms_of(made, zone)


# -- Date --------------------------------------------------------------------------------------------------------------
class JSDate(Thing):
    kind = "Date"

    def __init__(self, ms: Any) -> None:
        self.ms = math.nan if ms != ms or abs(ms) > MAX_MS else norm(math.trunc(ms))
        self.zone = ""

    @property
    def valid(self) -> bool:
        return self.ms == self.ms

    def number(self) -> Any:
        return self.ms

    def iso(self) -> str:
        if not self.valid:
            raise error("RangeError", "Invalid time value")
        t = local(self.ms, "utc")
        return f"{t:%Y-%m-%dT%H:%M:%S}.{t.microsecond // 1000:03d}Z" if t.year > 999 else \
            f"{t.year:04d}-{t:%m-%dT%H:%M:%S}.{t.microsecond // 1000:03d}Z"

    def plain(self) -> Any:
        return self.iso() if self.valid else None

    def string(self) -> str:
        return self.text(None)

    def text(self, run: Any, part: str = "") -> str:
        if not self.valid:
            return "Invalid Date"
        t = local(self.ms, run.zone if run is not None else self.zone)
        off = int((t.utcoffset() or timedelta()).total_seconds() // 60)
        day = f"{t:%a %b %d} {t.year:04d}"
        name = zone_text(t, "long")
        clock = f"{t:%H:%M:%S} GMT{'-' if off < 0 else '+'}{abs(off) // 60:02d}{abs(off) % 60:02d} ({name})"
        return day if part == "day" else clock if part == "time" else f"{day} {clock}"


def shown(ms: Any, tag: str, how: dict[str, Any], zone: str) -> str:
    """A moment written the way of a country, on the clock of a zone."""
    return date_text(local(ms, to_str(how["timeZone"]) if how.get("timeZone") else zone), tag, how)


def make_date(run: Any, args: list[Any]) -> JSDate:
    if not args:
        made = JSDate(run.now())
    elif len(args) == 1:
        v = args[0]
        made = JSDate(v.ms if isinstance(v, (JSDate, DateTime)) else read_ms(v, run.zone) if isinstance(v,
                                                                                                        str)
                                                                                                        else to_num(v))
    else:
        made = JSDate(_of_parts([to_num(a) for a in args], run.zone))
    made.zone = run.zone
    return made


def _of_parts(nums: list[Any], zone: str) -> Any:
    if any(n != n or abs(n) == math.inf for n in nums):
        return math.nan
    y, mo, *rest = [int(n) for n in nums] + ([] if len(nums) > 1 else [0])
    y += 1900 if 0 <= y <= 99 else 0
    rest += [1, 0, 0, 0, 0][len(rest):]
    return ms_of(wall(y, mo + 1, *rest[:5]), zone)


def utc_ms(run: Any, args: list[Any]) -> Any:
    return _of_parts([to_num(a) for a in args], "utc")


def _get_part(name: str, utc: bool) -> Any:
    def f(run: Any, d: JSDate, args: list[Any]) -> Any:
        if not d.valid:
            return math.nan
        t = local(d.ms, "utc" if utc else run.zone)
        return {"FullYear": t.year, "Month": t.month - 1, "Date": t.day, "Day": (t.weekday() + 1) % 7, "Hours": t.hour,
                "Minutes": t.minute, "Seconds": t.second, "Milliseconds": t.microsecond // 1000}[name]
    return f


_PARTS = ("FullYear", "Month", "Date", "Hours", "Minutes", "Seconds", "Milliseconds")


def _set_part(name: str, utc: bool) -> Any:
    first = _PARTS.index(name)

    def f(run: Any, d: JSDate, args: list[Any]) -> Any:
        zone = "utc" if utc else run.zone
        if not d.valid:
            return math.nan
        t = local(d.ms, zone)
        parts = [t.year, t.month - 1, t.day, t.hour, t.minute, t.second, t.microsecond // 1000]
        end = {"FullYear": 3, "Month": 3, "Date": 3}.get(name, 7)
        for i, a in enumerate(args[: end - first]):
            n = to_num(a)
            if n != n:
                d.ms = math.nan
                return d.ms
            parts[first + i] = int(n)
        d.ms = ms_of(wall(parts[0], parts[1] + 1, *parts[2:]), zone)
        return d.ms
    return f


def _set_time(run: Any, d: JSDate, args: list[Any]) -> Any:
    d.ms = norm(to_num(args[0] if args else undefined))
    return d.ms


def _to_text(date_: bool, time_: bool) -> Any:
    def f(run: Any, d: JSDate, args: list[Any]) -> str:
        if not d.valid:
            return "Invalid Date"
        opts = options(args[1] if len(args) > 1 else undefined)
        if not date_ and "dateStyle" in opts or not time_ and "timeStyle" in opts:
            raise error("TypeError", f"Invalid option : {'timeStyle' if date_ else 'dateStyle'}")
        how = opts if any(k in opts for k in ASKED) else {**opts, **({"_date": True} if date_ else {}),
                                                         **({"_time": True} if time_ else {})}
        if date_ and not time_ and "_date" not in how and not any(k in opts for k in DAYS):
            how = {**opts, "_date": True}
        if time_ and not date_ and "_time" not in how and not any(k in opts for k in CLOCK):
            how = {**opts, "_time": True}
        return shown(d.ms, tag_of(args[0] if args else undefined, run.locale), how, run.zone)
    return f


JSDate.METHODS = {
    "getTime": lambda r, d, a: d.ms, "valueOf": lambda r, d, a: d.ms, "toISOString": lambda r, d, a: d.iso(),
    "toJSON": lambda r, d, a: d.plain(), "toString": lambda r, d, a: d.text(r), "setTime": _set_time,
    "toDateString": lambda r, d, a: d.text(r, "day"), "toTimeString": lambda r, d, a: d.text(r, "time"),
    "toUTCString": lambda r, d, a: f"{local(d.ms, 'utc'):%a, %d %b %Y %H:%M:%S} GMT" if d.valid else "Invalid Date",
    "getTimezoneOffset": lambda r, d, a: -int((local(d.ms, r.zone).utcoffset() or timedelta()).total_seconds() // 60),
    "toLocaleString": _to_text(True, True), "toLocaleDateString": _to_text(True, False),
    "toLocaleTimeString": _to_text(False, True),
    **{f"get{u}{p}": _get_part(p, bool(u)) for p in (*_PARTS, "Day") for u in ("", "UTC")},
    **{f"set{u}{p}": _set_part(p, bool(u)) for p in _PARTS for u in ("", "UTC")},
    # the short ones, as a moment
    **{n: (lambda name: lambda r, d, a: _back(DateTime.METHODS[name](r, DateTime(d.ms, r.zone, r.locale), a), r))(n)
       for n in ("plus", "minus", "beginningOf", "endOfMonth", "extract", "format", "isBetween", "isDst", "isInLast",
                 "isWeekend", "diffTo", "diffToNow")},
    "toDateTime": lambda r, d, a: DateTime(d.ms, r.zone, r.locale), "isEmpty": lambda r, d, a: False,
    "isNotEmpty": lambda r, d, a: True, "toInt": lambda r, d, a: d.ms,
}


def _back(made: Any, run: Any) -> Any:
    if isinstance(made, DateTime):
        out = JSDate(made.ms)
        out.zone = run.zone
        return out
    return made


# -- a way of writing, kept --------------------------------------------------------------------------------------------
class Format(Thing):
    """``new Intl.DateTimeFormat(…)`` and ``NumberFormat``: a way of writing kept to be used."""

    def __init__(self, kind: str, tag: str, how: dict[str, Any]) -> None:
        self.kind, self.tag, self.how = kind, tag, how


def _format_date(run: Any, f: Format, args: list[Any]) -> str:
    v = args[0] if args else undefined
    ms = run.now() if v is undefined else v.ms if isinstance(v, (JSDate, DateTime)) else to_num(v)
    if ms != ms:
        raise error("RangeError", "Invalid time value")
    how = f.how if any(k in f.how for k in ASKED) else {**f.how, "_date": True}
    return shown(ms, f.tag, how, run.zone)


def _date_parts(run: Any, f: Format, args: list[Any]) -> list[Any]:
    """``formatToParts``: the parts by name; how people read the clock of another zone."""
    v = args[0] if args else undefined
    ms = run.now() if v is undefined else v.ms if isinstance(v, (JSDate, DateTime)) else to_num(v)
    text = _format_date(run, f, args)
    out: list[Any] = []
    for name in ("weekday", "year", "month", "day", "hour", "minute", "second"):
        if f.how.get(name):
            one = shown(ms, f.tag, {name: f.how[name], **{k: f.how[k] for k in ("timeZone", "hour12", "hourCycle")
                                                          if k in f.how}}, run.zone)
            if name == "hour":
                one = re.match(r"\d+", one).group()  # type: ignore[union-attr]
                one = "24" if f.how.get("hour12") is False and one == "00" and f.tag == "en-US" else one
            out.append({"type": name, "value": one.rjust(2, "0") if name in ("minute", "second") or
                        f.how[name] == "2-digit" and one.isdigit() else one})
    if half := re.search(r"[AP]M|[ap]\.?m\.?", text):
        out.append({"type": "dayPeriod", "value": half.group()})
    return out


Format.METHODS = {
    "format": lambda r, f, a: _format_date(r, f, a) if f.kind == "DateTimeFormat" else number_text(
        to_num(a[0] if a else undefined), f.tag, f.how, r.locale),
    "formatToParts": _date_parts,
    "resolvedOptions": lambda r, f, a: {"locale": f.tag, "timeZone": f.how.get("timeZone") or r.zone or "UTC"},
}


def date_format(run: Any, args: list[Any]) -> Format:
    return Format("DateTimeFormat", tag_of(args[0] if args else undefined, run.locale),
                  options(args[1] if len(args) > 1 else None))


def number_format(run: Any, args: list[Any]) -> Format:
    return Format("NumberFormat", tag_of(args[0] if args else undefined, run.locale),
                  options(args[1] if len(args) > 1 else None))


# -- DateTime ----------------------------------------------------------------------------------------------------------
UNITS = {"year": "years", "quarter": "quarters", "month": "months", "week": "weeks", "day": "days", "hour": "hours",
         "minute": "minutes", "second": "seconds", "millisecond": "milliseconds", "y": "years", "M": "months",
         "w": "weeks",
         "d": "days", "h": "hours", "m": "minutes", "s": "seconds", "ms": "milliseconds", "min": "minutes",
         "sec": "seconds"}
_MS = {"weeks": 604_800_000, "days": 86_400_000, "hours": 3_600_000, "minutes": 60_000, "seconds": 1000,
       "milliseconds": 1}
_LONG = ("years", "quarters", "months")


def unit_of(name: Any) -> str:
    name = to_str(name)
    low = name.lower()
    made = UNITS.get(name) or UNITS.get(low) or (low if low in UNITS.values() else None)
    if made is None:
        raise error("Error", f"Invalid unit {name}")
    return made


class DateTime(Thing):
    """A moment on the clock of a zone. It never changes: each step gives a new one."""

    kind = "DateTime"

    def __init__(self, ms: Any, zone: str = "", locale: str = "en-US") -> None:
        self.ms = math.nan if ms != ms or abs(ms) > MAX_MS else norm(math.floor(ms))
        self.zone, self.locale = zone, locale or "en-US"

    @property
    def valid(self) -> bool:
        return self.ms == self.ms

    def at(self) -> datetime:
        return local(self.ms, self.zone)

    def made(self, wall_: datetime) -> "DateTime":
        return DateTime(ms_of(wall_, self.zone), self.zone, self.locale)

    def number(self) -> Any:
        return self.ms

    def string(self) -> str:
        return self.iso() if self.valid else "Invalid DateTime"

    def plain(self) -> Any:
        return self.iso() if self.valid else None

    def iso(self, how: dict[str, Any] | None = None, part: str = "") -> str:
        how, t = how or {}, self.at()
        off = int((t.utcoffset() or timedelta()).total_seconds() // 60)
        day = f"{t.year:04d}-{t:%m-%d}"
        clock = f"{t:%H:%M}"
        ms = t.microsecond // 1000
        if not (truthy(how.get("suppressSeconds")) and not t.second and not ms):
            clock += f":{t:%S}" + ("" if truthy(how.get("suppressMilliseconds")) and not ms else f".{ms:03d}")
        if how.get("format") == "basic":
            day, clock = day.replace("-", ""), clock.replace(":", "")
        zone = "" if how.get("includeOffset") is False else "Z" if _is_utc(self.zone) else _off(off, ":")
        return day if part == "day" else clock + zone if part == "time" else f"{day}T{clock}{zone}"

    @classmethod
    def from_iso(cls, text: str, zone: str, locale: str, *, own: bool = False) -> "DateTime":
        """``own``: on the clock the text itself names."""
        got = _iso(text) if " " not in text.strip() else None
        if own and got and got[1]:
            zone = "utc" if got[1].upper() == "Z" else got[1]
        if not got or re.fullmatch(r"\d{4}", text.strip()) is None and re.fullmatch(r"\d+",
                                                                                    text.strip()) and len(text) < 7:
            return cls(math.nan, zone, locale)
        day, off, _ = got
        return cls(ms_of(day.replace(tzinfo=_offset(off)) if off else day, zone), zone, locale)

    @classmethod
    def from_format(cls, text: str, fmt: str, zone: str, locale: str) -> "DateTime":
        got = _read_format(text, fmt, locale)
        if got is None:
            return cls(math.nan, zone, locale)
        if "ms_" in got:
            return cls(got["ms_"], zone, locale)
        now = local(0, "utc")
        named = [k for k in ("year", "month", "day") if k in got]
        if not named:
            from time import time
            today = local(time() * 1000, zone)
            got.update(year=today.year, month=today.month, day=today.day)
        try:
            made = datetime(got.get("year", datetime.now().year if "year" not in got else now.year),
                            got.get("month", 1),
                            got.get("day", 1), got.get("hour", 0), got.get("minute", 0), got.get("second", 0),
                            got.get("ms", 0) * 1000)
        except ValueError:
            return cls(math.nan, zone, locale)
        if "zone" in got:
            return cls(ms_of(made.replace(tzinfo=_offset(got["zone"]) if got["zone"][0] in "+-Zz"
                                          else zone_of(got["zone"])),
                             zone), zone, locale)
        return cls(ms_of(made, zone), zone, locale)

    def moved(self, by: dict[str, Any], sign: int = 1) -> "DateTime":
        if not self.valid:
            return self
        t = self.at().replace(tzinfo=None)
        long_ = {k: by.get(k, 0) * sign for k in (*_LONG, "weeks", "days")}
        months = int(long_["years"] * 12 + long_["quarters"] * 3 + long_["months"])
        extra = (long_["years"] * 12 + long_["quarters"] * 3 + long_["months"] - months) * 30
        out = self
        whole_days = int(long_["weeks"] * 7 + long_["days"])
        if months or whole_days:
            y, m = t.year + (t.month - 1 + months) // 12, (t.month - 1 + months) % 12 + 1
            if not 1 <= y <= 9998:
                return DateTime(math.nan, self.zone, self.locale)
            t = t.replace(year=y, month=m, day=min(t.day, calendar.monthrange(y, m)[1])) + timedelta(days=whole_days)
            out = self.made(t)
        ms = (extra + long_["weeks"] * 7 + long_["days"] - whole_days) * 86_400_000
        ms += sum(by.get(k, 0) * sign * _MS[k] for k in ("hours", "minutes", "seconds", "milliseconds"))
        return DateTime(out.ms + ms, self.zone, self.locale) if ms else out

    def start(self, unit: str) -> "DateTime":
        if not self.valid:
            return self
        t = self.at().replace(tzinfo=None)
        if unit in ("hours", "minutes", "seconds"):  # by the clock's own minutes, not through a change of the clock
            size = _MS[unit]
            off = int((self.at().utcoffset() or timedelta()).total_seconds() * 1000)
            return DateTime((self.ms + off) // size * size - off, self.zone, self.locale)
        day = datetime(t.year, t.month, t.day)
        made = {"years": datetime(t.year, 1, 1), "quarters": datetime(t.year, (t.month - 1) // 3 * 3 + 1, 1),
                "months": datetime(t.year, t.month, 1), "weeks": day - timedelta(days=t.weekday()),
                "days": day}.get(unit)
        return self.made(made) if made else self

    def end(self, unit: str) -> "DateTime":
        return self.start(unit).moved({unit: 1}).moved({"milliseconds": -1})

    def diff(self, other: "DateTime", units: list[str]) -> "Duration":
        """The time from ``other`` to this one: the largest unit first, the last one with its part."""
        if not (self.valid and other.valid):
            return Duration({u: math.nan for u in units})
        order = [u for u in ("years", "quarters", "months", "weeks", "days", "hours", "minutes", "seconds",
                             "milliseconds")
                 if u in units] or ["milliseconds"]
        sign = 1 if self.ms >= other.ms else -1
        a, b = (other, self) if sign > 0 else (self, other)
        a = DateTime(a.ms, b.zone if sign < 0 else a.zone, a.locale)
        out: dict[str, Any] = {}
        for i, u in enumerate(order):
            if u in _LONG or u in ("weeks", "days"):
                n = self._count(a, b, u)
                at = a.moved({u: n})
                if i == len(order) - 1:
                    span = a.moved({u: n + 1}).ms - at.ms
                    n = norm(n + (b.ms - at.ms) / span) if span else n
            else:
                n = (b.ms - a.ms) // _MS[u]
                at = DateTime(a.ms + n * _MS[u], a.zone)
                if i == len(order) - 1:
                    n = norm((b.ms - a.ms) / _MS[u])
            out[u] = n * sign if n else 0
            a = at
        return Duration(out)

    @staticmethod
    def _count(a: "DateTime", b: "DateTime", unit: str) -> int:
        t, z = a.at(), b.at()
        n = {"years": z.year - t.year, "quarters": ((z.year - t.year) * 12 + z.month - t.month) // 3,
             "months": (z.year - t.year) * 12 + z.month - t.month}.get(unit)
        if n is None:
            n = (z.replace(tzinfo=None).date() - t.replace(tzinfo=None).date()).days // (7 if unit == "weeks" else 1)
        while n > 0 and a.moved({unit: n}).ms > b.ms:
            n -= 1
        return max(0, n)

    def get(self, key: str) -> Any:
        if not self.valid and key in _NUMBERS:
            return math.nan
        return super().get(key)


def moment(value: Any, zone: str = "") -> DateTime | None:
    """A point in time that a value says: milliseconds, or a text in one of the usual forms; None when it says none."""
    if isinstance(value, DateTime):
        return value
    if isinstance(value, JSDate) or isinstance(value, (int, float)) and not isinstance(value, bool):
        return DateTime(value.ms if isinstance(value, JSDate) else value, zone)
    if not isinstance(value, str) or not value.strip():
        return None
    made = DateTime.from_iso(value.strip(), zone, "en-US", own=True)
    return made if made.valid else DateTime(read_ms(value, zone), zone)


def _is_utc(zone: str) -> bool:
    if not zone:
        return datetime.now().astimezone().tzname() == "UTC"
    return zone.strip().lower() in ("utc", "z", "gmt", "etc/utc")


def _off(minutes: int, mark: str) -> str:
    return f"{'-' if minutes < 0 else '+'}{abs(minutes) // 60:02d}{mark}{abs(minutes) % 60:02d}"


_TOKENS = re.compile(r"'([^']*)'|([a-zA-Z])\2*|[^a-zA-Z']+|'")
_MACROS = {"D": "M/d/yyyy", "DD": "LLL d, yyyy", "DDD": "LLLL d, yyyy", "DDDD": "EEEE, LLLL d, yyyy", "t": "h:mm a",
           "tt": "h:mm:ss a", "ttt": "h:mm:ss a ZZZZ", "tttt": "h:mm:ss a ZZZZZ", "T": "HH:mm", "TT": "HH:mm:ss",
           "TTT": "HH:mm:ss ZZZZ", "TTTT": "HH:mm:ss ZZZZZ", "f": "M/d/yyyy, h:mm a", "ff": "LLL d, yyyy, h:mm a",
           "fff": "LLLL d, yyyy 'at' h:mm a ZZZZ", "ffff": "EEEE, LLLL d, yyyy 'at' h:mm a ZZZZZ",
           "F": "M/d/yyyy, h:mm:ss a", "FF": "LLL d, yyyy, h:mm:ss a",
           "FFF": "LLLL d, yyyy 'at' h:mm:ss a ZZZZ", "FFFF": "EEEE, LLLL d, yyyy 'at' h:mm:ss a ZZZZZ"}


def _local_week(t: datetime, tag: str) -> tuple[int, int]:
    """The year and the number of the week as a country counts them: from Sunday, the week of the 1st of January the
    first, in the United States; as ISO does elsewhere."""
    if tag not in ("en", "en-US", "en-CA", "pt-BR", "ja", "ja-JP"):
        return t.isocalendar()[:2]
    day = t.replace(tzinfo=None, hour=0, minute=0, second=0, microsecond=0)
    begin = day - timedelta(days=(day.weekday() + 1) % 7)
    year = (begin + timedelta(days=6)).year
    first = datetime(year, 1, 1)
    first -= timedelta(days=(first.weekday() + 1) % 7)
    return year, (begin - first).days // 7 + 1


def format_text(d: DateTime, fmt: str, tag: str = "") -> str:
    """``toFormat``: ``yyyy-LL-dd``, ``d MMMM``, ``HH:mm``."""
    if not d.valid:
        return "Invalid DateTime"
    t, tag = d.at(), tag or d.locale
    months, short, days, short_days = names(tag)
    if "d" not in fmt:
        months = [month_alone(tag, i) for i in range(1, 13)]
    out = []
    iso_year, iso_week, _ = t.isocalendar()
    own_year, own_week = _local_week(t, tag)
    off = int((t.utcoffset() or timedelta()).total_seconds() // 60)
    for m in _TOKENS.finditer(fmt):
        if m.group(1) is not None:
            out.append(m.group(1))
            continue
        k = m.group(0)
        if k in _MACROS:
            out.append(format_text(d, _MACROS[k], tag))
            continue
        ms = t.microsecond // 1000
        made: Any = {
            "S": ms, "SSS": f"{ms:03d}", "u": f"{ms:03d}".rstrip("0") or "0", "uu": f"{ms // 10:02d}", "uuu": ms // 100,
            "s": t.second, "ss": f"{t.second:02d}", "m": t.minute, "mm": f"{t.minute:02d}", "h": t.hour % 12 or 12,
            "hh": f"{t.hour % 12 or 12:02d}", "H": t.hour, "HH": f"{t.hour:02d}",
            "Z": _off(off, ":").replace(":00", "").replace(
                "+0", "+").replace("-0", "-") if off % 60 == 0 else _off(off, ":").replace("+0", "+").replace("-0",
                                                                                                              "-"),
            "ZZ": _off(off, ":"), "ZZZ": _off(off, ""), "ZZZZ": zone_text(t, "short"), "ZZZZZ": zone_text(t, "long"),
            "z": d.zone if d.zone and not _is_utc(d.zone) else "UTC" if _is_utc(d.zone) else t.tzname(),
            "a": (country(tag).half or ("AM", "PM"))[t.hour > 11], "d": t.day, "dd": f"{t.day:02d}",
            "c": t.weekday() + 1, "E": t.weekday() + 1,
            "ccc": short_days[t.weekday()], "EEE": short_days[t.weekday()], "cccc": days[t.weekday()],
            "EEEE": days[t.weekday()], "ccccc": days[t.weekday()][0], "EEEEE": days[t.weekday()][0], "L": t.month,
            "M": t.month,
            "LL": f"{t.month:02d}", "MM": f"{t.month:02d}", "LLL": short[t.month - 1], "MMM": short[t.month - 1],
            "LLLL": months[t.month - 1], "MMMM": months[t.month - 1], "LLLLL": months[t.month - 1][0],
            "MMMMM": months[t.month - 1][0], "y": t.year, "yy": f"{t.year % 100:02d}", "yyyy": f"{t.year:04d}",
            "yyyyyy": f"{t.year:06d}", "G": "AD", "GG": "Anno Domini", "GGGGG": "A", "kk": f"{iso_year % 100:02d}",
            "kkkk": f"{iso_year:04d}", "W": iso_week, "WW": f"{iso_week:02d}", "o": t.timetuple().tm_yday,
            "ooo": f"{t.timetuple().tm_yday:03d}", "q": (t.month - 1) // 3 + 1, "qq": f"{(t.month - 1) // 3 + 1:02d}",
            "X": d.ms // 1000, "x": d.ms, "n": own_week, "nn": f"{own_week:02d}", "ii": f"{own_year % 100:02d}",
            "iiii": f"{own_year:04d}"}.get(k, k)
        out.append(str(made))
    return "".join(out)


def _read_format(text: str, fmt: str, tag: str) -> dict[str, Any] | None:
    """A text read by a format; None when it is not written so."""
    months, short, days, short_days = names(tag)
    either = lambda xs: "|".join(re.escape(x) for x in sorted(xs, key=len, reverse=True))  # noqa: E731
    two, one = r"(\d{2})", r"(\d{1,2})"
    known = {"yyyy": ("year", r"(\d{4})"), "y": ("year", r"(\d{1,6})"), "yy": ("yy", two), "MM": ("month", two),
             "LL": ("month", two), "M": ("month", one), "L": ("month", one), "MMM": ("mon", f"({either(short)})"),
             "LLL": ("mon", f"({either(short)})"), "MMMM": ("mon", f"({either(months)})"),
             "LLLL": ("mon", f"({either(months)})"),
             "dd": ("day", two), "d": ("day", one), "HH": ("hour", two), "H": ("hour", one), "hh": ("hour", two),
             "h": ("hour", one), "mm": ("minute", two), "m": ("minute", one), "ss": ("second", two),
             "s": ("second", one),
             "SSS": ("ms", r"(\d{3})"), "S": ("ms", r"(\d{1,3})"), "a": ("half", r"([AaPp]\.?[Mm]\.?)"),
             "Z": ("zone", r"([+-]\d{1,2}(?::\d{2})?)"), "ZZ": ("zone", r"([+-]\d{2}:?\d{2}|Z)"),
             "ZZZ": ("zone", r"([+-]\d{4}|Z)"), "z": ("zone", r"([A-Za-z_]+(?:/[A-Za-z_\-]+)*)"),
             "EEE": ("", f"({either(short_days)})"), "ccc": ("", f"({either(short_days)})"),
             "EEEE": ("", f"({either(days)})"), "cccc": ("", f"({either(days)})"), "X": ("s_", r"(\d{1,13}(?:\.\d+)?)"),
             "x": ("ms_", r"(\d{1,16})")}
    rx, found = "", []
    for m in _TOKENS.finditer("".join(_MACROS.get(t.group(0), t.group(0)) for t in _TOKENS.finditer(fmt))):
        if m.group(1) is not None:
            rx += re.escape(m.group(1))
        elif m.group(0) in known:
            name, part = known[m.group(0)]
            found.append(name)
            rx += part
        elif m.group(2):
            return None
        else:
            rx += re.escape(m.group(0)).replace("\\ ", r"[\s\u202f\u00a0]+").replace("\u202f", r"[\s\u202f\u00a0]+")
    got = re.fullmatch(rx, text.strip(), re.I)
    if not got:
        return None
    out: dict[str, Any] = {}
    for name, value in zip(found, got.groups()):
        if name == "mon":
            low = value.lower()
            out["month"] = next(i for i, (a, b) in enumerate(zip(months, short), 1) if low in (a.lower(), b.lower()))
        elif name == "yy":
            out["year"] = int(value) + (1900 if int(value) > 60 else 2000)
        elif name == "s_":
            out["ms_"] = float(value) * 1000
        elif name == "ms_":
            out["ms_"] = int(value)
        elif name in ("half", "zone"):
            out[name] = value
        elif name:
            out[name] = int(value)
    if "half" in out and "hour" in out:
        out["hour"] = out["hour"] % 12 + (12 if out["half"][0].lower() == "p" else 0)
    return out


class Duration(Thing):
    kind = "Duration"

    def __init__(self, values: dict[str, Any]) -> None:
        self.values = values

    def ms(self) -> Any:
        size = {"years": 31_536_000_000, "quarters": 7_862_400_000, "months": 2_592_000_000, **_MS}
        return norm(sum(v * size[k] for k, v in self.values.items()))

    def number(self) -> Any:
        return self.ms()

    def iso(self) -> str:
        v = self.values
        day = "".join(f"{to_str(v[k])}{m}" for k, m in (("years", "Y"), ("months", "M"), ("weeks", "W"),
                                                        ("days", "D")) if v.get(k))
        secs = norm(v.get("seconds", 0) + v.get("milliseconds", 0) / 1000)
        clock = "".join(f"{to_str(v[k])}{m}" for k, m in (("hours", "H"), ("minutes", "M")) if v.get(k)) + (
            f"{to_str(secs)}S" if secs else "")
        return "P" + day + ("T" + clock if clock else "") if day or clock else "PT0S"

    def string(self) -> str:
        return self.iso()

    def plain(self) -> Any:
        return self.iso() if self.ms() == self.ms() else None

    def shifted(self, units: list[str]) -> "Duration":
        """The same time in other units: from the largest down, the rest in the last."""
        size = {"years": 31_536_000_000, "quarters": 7_862_400_000, "months": 2_592_000_000, **_MS}
        order = [u for u in size if u in units]
        if self.ms() != self.ms():
            return Duration({u: math.nan for u in order})
        left, out = self.ms(), {}
        for i, u in enumerate(order):
            out[u] = norm(left / size[u]) if i == len(order) - 1 else math.trunc(left / size[u])
            left -= out[u] * size[u]
        return Duration(out)

    def get(self, key: str) -> Any:
        return self.values.get(key, 0) if key in UNITS.values() else super().get(key)


def as_duration(value: Any) -> dict[str, Any]:
    if isinstance(value, Duration):
        return value.values
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return {"milliseconds": value}
    if isinstance(value, dict):
        return {unit_of(k): _amount(v, k) for k, v in value.items() if not nullish(v)}
    if isinstance(value, str) and (m := re.fullmatch(
            r"P(?:(\d+)Y)?(?:(\d+)M)?(?:(\d+)W)?(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?)?", value)):
        return {k: norm(float(v)) for k, v in zip(("years", "months", "weeks", "days", "hours", "minutes", "seconds"),
                                                  m.groups()) if v}
    raise error("Error", f"Unknown duration {to_str(value)[:60]}")


def _amount(value: Any, unit: Any) -> Any:
    n = to_num(value)
    if n != n or isinstance(value, bool) or isinstance(value, str) and not value.strip():
        raise error("Error", f"{to_str(value)[:60]!r} is not a number of {to_str(unit)}")
    return n


def _span(args: list[Any]) -> dict[str, Any]:
    """What ``plus`` and ``minus`` are given: ``{days: 3}``, ``3, 'days'``, or milliseconds."""
    if len(args) > 1 and not nullish(args[1]):
        return {unit_of(args[1]): _amount(args[0], args[1]) if not nullish(args[0]) else 0}
    return as_duration(args[0] if args else 0)


def _dt(value: Any, run: Any) -> DateTime:
    if isinstance(value, DateTime):
        return value
    if isinstance(value, JSDate):
        return DateTime(value.ms, run.zone, run.locale)
    if isinstance(value, str):
        made = DateTime.from_iso(value, run.zone, run.locale)
        return made if made.valid else DateTime(read_ms(value, run.zone), run.zone, run.locale)
    return DateTime(to_num(value), run.zone, run.locale)


def _set(run: Any, d: DateTime, args: list[Any]) -> DateTime:
    t = d.at().replace(tzinfo=None)
    given = {("weekday" if k in ("weekday", "weekdays") else "ordinal" if k == "ordinal" else "weekNumber"
              if k == "weekNumber"
              else unit_of(k)): int(to_num(v)) for k, v in options(args[0] if args else {}).items()}
    if "weekday" in given or "weekNumber" in given:
        y, w, wd = t.isocalendar()
        day = date.fromisocalendar(y, given.get("weekNumber", w), given.get("weekday", wd))
        t = t.replace(year=day.year, month=day.month, day=day.day)
    if "ordinal" in given:
        t = t.replace(month=1, day=1) + timedelta(days=given["ordinal"] - 1)
    y, m = given.get("years", t.year), given.get("months", t.month)
    day_ = given.get("days", min(t.day, calendar.monthrange(y, m)[1]) if 1 <= m <= 12 else t.day)
    return d.made(wall(y, m, day_, given.get("hours", t.hour), given.get("minutes", t.minute),
                       given.get("seconds", t.second),
                       given.get("milliseconds", t.microsecond // 1000)))


def _set_zone(run: Any, d: DateTime, args: list[Any]) -> DateTime:
    zone = to_str(args[0]) if args and not nullish(args[0]) else run.zone
    zone = run.zone if zone in ("local", "system", "default") else zone
    zone_of(zone)
    if len(args) > 1 and truthy(options(args[1]).get("keepLocalTime")):
        return DateTime(ms_of(d.at().replace(tzinfo=None), zone), zone, d.locale)
    return DateTime(d.ms, zone, d.locale)


def _diff(run: Any, d: DateTime, args: list[Any]) -> Duration:
    units = args[1] if len(args) > 1 and not nullish(args[1]) else "milliseconds"
    return d.diff(_dt(args[0] if args else undefined, run), [unit_of(u) for u in (units if isinstance(units,
                                                                                                      list)
                                                                                                      else [units])])


def _diff_to(run: Any, d: DateTime, args: list[Any]) -> Any:
    units = args[1] if len(args) > 1 and not nullish(args[1]) else "days"
    many = units if isinstance(units, list) and units else [units] if not isinstance(units, list) else ["days"]
    made = d.diff(_dt(args[0] if args else undefined, run), [unit_of(u) for u in many])
    return dict(made.values) if len(many) > 1 else made.values[unit_of(many[0])]


def _relative(run: Any, d: DateTime, args: list[Any]) -> Any:
    how = options(args[0] if args else {})
    base = _dt(how["base"], run) if "base" in how else DateTime(run.now(), d.zone)
    ms = d.ms - base.ms
    for unit, size in (("year", 31_536_000_000), ("quarter", 7_862_400_000), ("month", 2_592_000_000),
                       ("week", 604_800_000),
                       ("day", 86_400_000), ("hour", 3_600_000), ("minute", 60_000), ("second", 1000)):
        if abs(ms) >= size and unit != "quarter" or unit == "second":
            n = math.trunc(d.diff(base, [unit + "s"]).values[unit + "s"])
            words = f"{abs(n)} {unit}{'' if abs(n) == 1 else 's'}"
            return f"{words} ago" if ms < 0 else f"in {words}"
    return ""


def _to_locale(run: Any, d: DateTime, args: list[Any]) -> str:
    how = options(args[0] if args else {})
    more = options(args[1] if len(args) > 1 else {})
    tag = tag_of(more.get("locale", undefined), d.locale)
    if not any(k in how for k in ASKED):
        how = {**how, "_date": True}
    return shown(d.ms, tag, how, d.zone) if d.valid else "Invalid DateTime"


def _between(run: Any, d: DateTime, args: list[Any]) -> bool:
    a, b = sorted(_dt(x, run).ms for x in args[:2])
    return a < d.ms < b


def _in_last(run: Any, d: DateTime, args: list[Any]) -> bool:
    n, unit = (args + [0, "minutes"][len(args):])[:2]
    now = DateTime(run.now(), run.zone)
    return now.moved({unit_of(unit): to_num(n)}, -1).ms <= d.ms <= now.ms


def _extract(run: Any, d: DateTime, args: list[Any]) -> Any:
    name = to_str(args[0]) if args else "week"
    name = {"week": "weekNumber", "yearDayNumber": "ordinal"}.get(name, UNITS.get(name, name))
    return d.get(name[:-1] if name in UNITS.values() else name)


def _js(run: Any, d: DateTime, args: list[Any]) -> JSDate:
    made = JSDate(d.ms)
    made.zone = run.zone
    return made


def _object(run: Any, d: DateTime, args: list[Any]) -> dict[str, int]:
    t = d.at()
    return {"year": t.year, "month": t.month, "day": t.day, "hour": t.hour, "minute": t.minute, "second": t.second,
            "millisecond": t.microsecond // 1000}


def _first(args: list[Any], default: Any = undefined) -> Any:
    return args[0] if args else default


DateTime.METHODS = {
    "toFormat": lambda r, d, a: format_text(d, to_str(_first(a)),
                                            tag_of(options(a[1] if len(a) > 1 else {}).get("locale", undefined),
                                                                     d.locale)),
    "toISO": lambda r, d, a: d.iso(options(_first(a))) if d.valid else None,
    "toISODate": lambda r, d, a: d.iso(options(_first(a)), "day") if d.valid else None,
    "toISOTime": lambda r, d, a: d.iso(options(_first(a)), "time") if d.valid else None,
    "toString": lambda r, d, a: d.string(), "toJSON": lambda r, d, a: d.plain(), "valueOf": lambda r, d, a: d.ms,
    "toMillis": lambda r, d, a: d.ms, "toSeconds": lambda r, d, a: norm(d.ms / 1000),
    "toUnixInteger": lambda r, d, a: norm(math.floor(d.ms / 1000)) if d.valid else math.nan, "toJSDate": _js,
    "toBSON": _js,
    "toObject": _object, "toLocaleString": _to_locale, "toRelative": _relative,
    "toSQL": lambda r, d, a: format_text(d, "yyyy-LL-dd HH:mm:ss.SSS ZZ"),
    "toSQLDate": lambda r, d, a: format_text(d, "yyyy-LL-dd"), "toSQLTime": lambda r, d,
    a: format_text(d, "HH:mm:ss.SSS ZZ"),
    "toRFC2822": lambda r, d, a: format_text(d, "EEE, dd LLL yyyy HH:mm:ss ZZZ"),
    "toHTTP": lambda r, d, a: format_text(DateTime(d.ms, "utc"), "EEE, dd LLL yyyy HH:mm:ss 'GMT'"),
    "plus": lambda r, d, a: d.moved(_span(a)), "minus": lambda r, d, a: d.moved(_span(a), -1),
    "startOf": lambda r, d, a: d.start(unit_of(_first(a))), "endOf": lambda r, d, a: d.end(unit_of(_first(a))),
    "set": _set, "setZone": _set_zone, "setLocale": lambda r, d, a: DateTime(d.ms, d.zone, tag_of(_first(a), d.locale)),
    "reconfigure": lambda r, d, a: DateTime(d.ms, d.zone, tag_of(options(_first(a)).get("locale", undefined),
                                                                 d.locale)),
    "toUTC": lambda r, d, a: DateTime(d.ms, "utc", d.locale), "toLocal": lambda r, d,
    a: DateTime(d.ms, r.zone, d.locale),
    "diff": _diff, "diffNow": lambda r, d, a: _diff(r, d, [DateTime(r.now(), d.zone), *a]),
    "hasSame": lambda r, d, a: d.start(unit_of(a[1])).ms <= _set_zone(r, _dt(a[0], r), [d.zone or "local"]).ms <=
    d.end(unit_of(a[1])).ms, "equals": lambda r, d, a: isinstance(_first(a), DateTime) and a[0].ms == d.ms,
    "get": lambda r, d, a: d.get(to_str(_first(a))),
    # the short ones
    "beginningOf": lambda r, d, a: d.start(unit_of(_first(a, "week"))), "endOfMonth": lambda r, d, a: d.end("months"),
    "extract": _extract, "format": lambda r, d, a: format_text(d, to_str(_first(a))), "isBetween": _between,
    "isDst": lambda r, d, a: d.valid and bool(d.at().dst()), "isInLast": _in_last,
    "isWeekend": lambda r, d, a: d.valid and d.at().weekday() > 4,
    "diffTo": _diff_to, "diffToNow": lambda r, d, a: _diff_to(r, d, [DateTime(r.now(), d.zone), *a]),
    "toDateTime": lambda r, d, a: d, "isEmpty": lambda r, d, a: False, "isNotEmpty": lambda r, d, a: True,
    "toInt": lambda r, d, a: d.ms,
}
_NUMBERS = {"year", "month", "day", "hour", "minute", "second", "millisecond", "weekday", "weekNumber", "weekYear",
            "ordinal",
            "quarter", "daysInMonth", "daysInYear", "offset"}
DateTime.GETTERS = {
    "year": lambda d: d.at().year, "month": lambda d: d.at().month, "day": lambda d: d.at().day,
    "hour": lambda d: d.at().hour,
    "minute": lambda d: d.at().minute, "second": lambda d: d.at().second,
    "millisecond": lambda d: d.at().microsecond // 1000,
    "weekday": lambda d: d.at().isoweekday(), "weekNumber": lambda d: d.at().isocalendar()[1],
    "weekYear": lambda d: d.at().isocalendar()[0], "ordinal": lambda d: d.at().timetuple().tm_yday,
    "quarter": lambda d: (d.at().month - 1) // 3 + 1, "daysInMonth": lambda d: calendar.monthrange(d.at().year,
                                                                                                   d.at().month)[1],
    "daysInYear": lambda d: 365 + calendar.isleap(d.at().year), "isInLeapYear": lambda d: calendar.isleap(d.at().year),
    "offset": lambda d: int((d.at().utcoffset() or timedelta()).total_seconds() // 60), "isValid": lambda d: d.valid,
    "isInDST": lambda d: bool(d.at().dst()), "ts": lambda d: d.ms, "locale": lambda d: d.locale,
    "zoneName": lambda d: "UTC" if _is_utc(d.zone) else d.zone or d.at().tzname(),
    "offsetNameShort": lambda d: zone_text(d.at(), "short"), "offsetNameLong": lambda d: zone_text(d.at(), "long"),
    "monthLong": lambda d: format_text(d, "LLLL"), "monthShort": lambda d: format_text(d, "LLL"),
    "weekdayLong": lambda d: format_text(d, "cccc"), "weekdayShort": lambda d: format_text(d, "ccc"),
    "invalidReason": lambda d: None if d.valid else "unparsable",
    "isWeekend": lambda d: d.valid and d.at().weekday() > 4,
}
Duration.METHODS = {
    "as": lambda r, d, a: d.shifted([unit_of(_first(a))]).values[unit_of(a[0])], "toObject": lambda r, d,
    a: dict(d.values),
    "toMillis": lambda r, d, a: d.ms(), "valueOf": lambda r, d, a: d.ms(), "toISO": lambda r, d, a: d.iso(),
    "toString": lambda r, d, a: d.iso(), "toJSON": lambda r, d, a: d.iso(),
    "shiftTo": lambda r, d, a: d.shifted([unit_of(u) for u in a]) if a else d,
    "normalize": lambda r, d, a: d.shifted(list(d.values)),
    "plus": lambda r, d, a: Duration({k: d.values.get(k, 0) + v for k, v in _span(a).items()} | {
        k: v for k, v in d.values.items() if k not in _span(a)}),
    "negate": lambda r, d, a: Duration({k: -v for k, v in d.values.items()}), "get": lambda r, d,
    a: d.get(unit_of(_first(a))),
    "toFormat": lambda r, d, a: _duration_text(d, to_str(_first(a))),
    "toHuman": lambda r, d, a: ", ".join(f"{to_str(v)} {k if v != 1 else k[:-1]}" for k, v in d.values.items()),
}
Duration.GETTERS = {"isValid": lambda d: True}


def _duration_text(d: Duration, fmt: str) -> str:
    units = {"S": "milliseconds", "s": "seconds", "m": "minutes", "h": "hours", "d": "days", "w": "weeks",
             "M": "months", "y": "years"}
    asked = [units[m.group(2)] for m in _TOKENS.finditer(fmt) if m.group(2) in units]
    v = d.shifted(asked).values if asked else {}
    def said(m: Any) -> str:
        if m.group(1) is not None:
            return m.group(1)
        unit = units.get(m.group(2))
        return str(math.trunc(v[unit])).rjust(len(m.group(0)), "0") if unit else m.group(0)
    return "".join(said(m) for m in _TOKENS.finditer(fmt))


def _zoned(run: Any, args: list[Any], i: int) -> tuple[str, str]:
    """The zone and the language given with a moment (``{zone: 'Europe/Rome'}``)."""
    how = options(args[i] if len(args) > i else {})
    zone = to_str(how["zone"]) if how.get("zone") else run.zone
    zone_of(zone)
    return zone, tag_of(how.get("locale", undefined), run.locale)


def _from_iso(run: Any, args: list[Any]) -> DateTime:
    text, how = _first(args), options(args[1] if len(args) > 1 else {})
    if not isinstance(text, str):
        return DateTime(math.nan, run.zone, run.locale)
    zone, locale = _zoned(run, args, 1)
    got = _iso(text)
    if got and got[1] and truthy(how.get("setZone")):
        zone = "utc" if got[1].upper() == "Z" else got[1]
    return DateTime.from_iso(text, zone, locale)


def _of_object(run: Any, args: list[Any]) -> DateTime:
    zone, locale = _zoned(run, args, 1)
    given = {unit_of(k): int(to_num(v)) for k, v in options(_first(args)).items()}
    now = local(run.now(), zone)
    order = ("years", "months", "days", "hours", "minutes", "seconds", "milliseconds")
    whole = {"years": now.year, "months": now.month, "days": now.day}
    top = min((order.index(k) for k in given if k in order), default=7)
    parts = [given.get(k, whole.get(k, 0) if i < top else 1 if i < 3 else 0) for i, k in enumerate(order)]
    return DateTime(ms_of(wall(*parts), zone), zone, locale)


def _by_parts(zone_utc: bool) -> Any:
    def f(run: Any, args: list[Any]) -> DateTime:
        nums = [int(to_num(a)) for a in args if isinstance(a, (int, float)) and not isinstance(a, bool)]
        zone = "utc" if zone_utc else run.zone
        if not nums:
            return DateTime(run.now(), zone, run.locale)
        return DateTime(ms_of(wall(*(nums + [1, 1, 0, 0, 0, 0][len(nums) - 1:] if len(nums) < 7 else nums[:7])), zone),
                        zone, run.locale)
    return f


def _edge(name: str, pick: Any) -> Native:
    def f(run: Any, args: list[Any]) -> Any:
        items = args[0] if len(args) == 1 and isinstance(args[0], list) else args
        return pick(items, key=lambda d: d.ms) if items else undefined
    return Native(f, name)


def _counted(value: Any, name: str) -> Any:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise error("Error", f"{name} requires a numerical input, but received {to_str(value)[:60]!r}")
    return value


MOMENTS: dict[str, Any] = {
    "now": Native(lambda r, a: DateTime(r.now(), r.zone, r.locale), "now"), "local": Native(_by_parts(False), "local"),
    "utc": Native(_by_parts(True), "utc"), "fromISO": Native(_from_iso, "fromISO"),
    "fromObject": Native(_of_object, "fromObject"),
    "fromFormat": Native(lambda r, a: DateTime.from_format(to_str(_first(a)), to_str(a[1] if len(a) > 1 else ""),
                                                           *_zoned(r, a, 2)),
                         "fromFormat"),
    "fromMillis": Native(lambda r, a: DateTime(_counted(_first(a), "fromMillis"), *_zoned(r, a, 1)), "fromMillis"),
    "fromSeconds": Native(lambda r, a: DateTime(_counted(_first(a), "fromSeconds") * 1000, *_zoned(r, a, 1)),
                          "fromSeconds"),
    "fromJSDate": Native(lambda r, a: DateTime(a[0].ms if a and isinstance(a[0], JSDate) else math.nan,
                                               *_zoned(r, a, 1)), "fromJSDate"),
    "fromSQL": Native(lambda r, a: DateTime.from_iso(to_str(_first(a)).replace(" ", "T", 1).replace(" ", ""),
                                                     *_zoned(r, a, 1)), "fromSQL"),
    "fromRFC2822": Native(lambda r, a: DateTime(read_ms(to_str(_first(a)), r.zone), *_zoned(r, a, 1)), "fromRFC2822"),
    "fromHTTP": Native(lambda r, a: DateTime(read_ms(to_str(_first(a)), r.zone), *_zoned(r, a, 1)), "fromHTTP"),
    "isDateTime": Native(lambda r, a: isinstance(_first(a), DateTime), "isDateTime"), "max": _edge("max", max),
    "min": _edge("min", min),
    "DATE_SHORT": {"year": "numeric", "month": "numeric", "day": "numeric"},
    "DATE_MED": {"year": "numeric", "month": "short", "day": "numeric"},
    "DATE_MED_WITH_WEEKDAY": {"year": "numeric", "month": "short", "day": "numeric", "weekday": "short"},
    "DATE_FULL": {"year": "numeric", "month": "long", "day": "numeric"},
    "DATE_HUGE": {"year": "numeric", "month": "long", "day": "numeric", "weekday": "long"},
    "TIME_SIMPLE": {"hour": "numeric", "minute": "numeric"},
    "TIME_WITH_SECONDS": {"hour": "numeric", "minute": "numeric", "second": "numeric"},
    "TIME_24_SIMPLE": {"hour": "numeric", "minute": "numeric", "hourCycle": "h23"},
    "TIME_24_WITH_SECONDS": {"hour": "numeric", "minute": "numeric", "second": "numeric", "hourCycle": "h23"},
    "TIME_24_WITH_SHORT_OFFSET": {"hour": "numeric", "minute": "numeric", "second": "numeric", "hourCycle": "h23",
                                  "timeZoneName": "short"},
    "DATETIME_SHORT": {"year": "numeric", "month": "numeric", "day": "numeric", "hour": "numeric", "minute": "numeric"},
    "DATETIME_MED": {"year": "numeric", "month": "short", "day": "numeric", "hour": "numeric", "minute": "numeric"},
    "DATETIME_FULL": {"year": "numeric", "month": "long", "day": "numeric", "hour": "numeric", "minute": "numeric",
                      "timeZoneName": "short"},
}
DURATIONS: dict[str, Any] = {
    "fromObject": Native(lambda r, a: Duration(as_duration(_first(a))), "fromObject"),
    "fromMillis": Native(lambda r, a: Duration({"milliseconds": to_num(_first(a))}), "fromMillis"),
    "fromISO": Native(lambda r, a: Duration(as_duration(_first(a))), "fromISO"),
}


class Interval(Thing):
    kind = "Interval"

    def __init__(self, a: DateTime, b: DateTime) -> None:
        self.a, self.b = a, b


def _long(i: Interval, unit: str) -> Any:
    return i.b.diff(i.a, [unit]).values[unit]


Interval.METHODS = {
    "length": lambda r, i, a: _long(i, unit_of(_first(a, "milliseconds"))),
    "count": lambda r, i, a: math.floor(i.b.start(unit_of(_first(a, "days"))).diff(i.a.start(unit_of(_first(a,
                                                                                                            "days"))),
                                                                                                            [unit_of(
        _first(a, "days"))]).values[unit_of(_first(a, "days"))]) + 1,
    "contains": lambda r, i, a: i.a.ms <= _dt(_first(a), r).ms < i.b.ms,
    "toDuration": lambda r, i, a: i.b.diff(i.a, [unit_of(u) for u in (_first(a) if isinstance(_first(a), list) else a)]
                                           or ["milliseconds"]),
}
Interval.GETTERS = {"start": lambda i: i.a, "end": lambda i: i.b,
                    "isValid": lambda i: i.a.valid and i.b.valid and i.a.ms <= i.b.ms}
INTERVALS: dict[str, Any] = {"fromDateTimes": Native(lambda r, a: Interval(_dt(a[0], r), _dt(a[1], r)),
                                                     "fromDateTimes")}
