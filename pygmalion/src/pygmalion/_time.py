"""Time for personas: ISO dates and datetimes on one timeline, and exact ages.

Every moment is held as a naive UTC ``datetime``. A date means the start of that day, so "as of 2020-05-01" is
midnight before anything that happened on the first of May: a persona never knows the events of the day it is
asked about unless they carry an earlier time. A datetime with an offset (or ``Z``) is converted to UTC.
"""
from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Union

When = Union[str, date, datetime]


def parse_time(value: When) -> datetime:
    """An ISO date or datetime (``2020-05-01``, ``2020-05-01T14:30``, ``…Z``, ``…+03:00``) as naive UTC."""
    if isinstance(value, datetime):
        moment = value
    elif isinstance(value, date):
        moment = datetime(value.year, value.month, value.day)
    else:
        text = str(value).strip()
        if text.endswith(("Z", "z")):
            text = text[:-1] + "+00:00"  # Python 3.10 does not read the Z suffix
        try:
            moment = datetime.fromisoformat(text)
        except ValueError:
            raise ValueError(f"not an ISO date or datetime: {value!r}") from None
    if moment.tzinfo is not None:
        moment = moment.astimezone(timezone.utc).replace(tzinfo=None)
    return moment


def days_between(earlier: datetime, later: datetime) -> float:
    """Days from ``earlier`` to ``later`` (negative when ``later`` comes first)."""
    return (later - earlier).total_seconds() / 86400.0


def years_between(born: datetime, moment: datetime) -> float:
    """Exact age in years: the birthdays passed, plus the share of the current year of life that has gone by.
    On the birthday itself the age is a whole number; someone born on 29 February has it on the 28th."""
    years = moment.year - born.year
    if (moment.month, moment.day, moment.time()) < (born.month, born.day, born.time()):
        years -= 1
    last, upcoming = _anniversary(born, born.year + years), _anniversary(born, born.year + years + 1)
    return years + (moment - last).total_seconds() / (upcoming - last).total_seconds()


def at_age(born: datetime, age: float) -> datetime:
    """The moment someone born at ``born`` reaches ``age``: the inverse of ``years_between``."""
    whole = int(age // 1)
    last, upcoming = _anniversary(born, born.year + whole), _anniversary(born, born.year + whole + 1)
    return last + (upcoming - last) * (age - whole)


def stamp(moment: datetime) -> str:
    """A moment as ISO text: a date at midnight, else a date and time."""
    if moment.time() == datetime.min.time():
        return moment.date().isoformat()
    if moment.microsecond:
        return moment.isoformat(timespec="microseconds")
    return moment.isoformat(timespec="seconds" if moment.second else "minutes")


def _anniversary(born: datetime, year: int) -> datetime:
    try:
        return born.replace(year=year)
    except ValueError:  # 29 February in a common year
        return born.replace(year=year, day=28)
