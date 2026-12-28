"""How a date and a number are written in a country: the names of months and days, the order of a date's parts, the
marks in a number. Languages that are not here are written as English."""
from __future__ import annotations

import re
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from .values import error, to_int, to_str, truthy, undefined

_NAMES = {  # months, short months, days from Monday, short days
    "en": ("January February March April May June July August September October November December",
           "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec",
           "Monday Tuesday Wednesday Thursday Friday Saturday Sunday",
           "Mon Tue Wed Thu Fri Sat Sun"),
    "ru": ("января февраля марта апреля мая июня июля августа сентября октября ноября декабря",
           "янв. февр. мар. апр. мая июн. июл. авг. сент. окт. нояб. дек.",
           "понедельник вторник среда четверг пятница суббота воскресенье", "пн вт ср чт пт сб вс"),
    "de": ("Januar Februar März April Mai Juni Juli August September Oktober November Dezember",
           "Jan. Feb. März Apr. Mai Juni Juli Aug. Sept. Okt. Nov. Dez.",
           "Montag Dienstag Mittwoch Donnerstag Freitag Samstag Sonntag", "Mo Di Mi Do Fr Sa So"),
    "fr": ("janvier février mars avril mai juin juillet août septembre octobre novembre décembre",
           "janv. févr. mars avr. mai juin juil. août sept. oct. nov. déc.",
           "lundi mardi mercredi jeudi vendredi samedi dimanche", "lun. mar. mer. jeu. ven. sam. dim."),
    "es": ("enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre",
           "ene feb mar abr may jun jul ago sept oct nov dic", "lunes martes miércoles jueves viernes sábado domingo",
           "lun mar mié jue vie sáb dom"),
    "it": ("gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre",
           "gen feb mar apr mag giu lug ago set ott nov dic",
           "lunedì martedì mercoledì giovedì venerdì sabato domenica",
           "lun mar mer gio ven sab dom"),
    "pt": ("janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro",
           "jan. fev. mar. abr. mai. jun. jul. ago. set. out. nov. dez.",
           "segunda-feira terça-feira quarta-feira quinta-feira sexta-feira sábado domingo",
           "seg. ter. qua. qui. sex. sáb. dom."),
    "id": ("Januari Februari Maret April Mei Juni Juli Agustus September Oktober November Desember",
           "Jan Feb Mar Apr Mei Jun Jul Agu Sep Okt Nov Des", "Senin Selasa Rabu Kamis Jumat Sabtu Minggu",
           "Sen Sel Rab Kam Jum Sab Min"),
    "nl": ("januari februari maart april mei juni juli augustus september oktober november december",
           "jan feb mrt apr mei jun jul aug sep okt nov dec",
           "maandag dinsdag woensdag donderdag vrijdag zaterdag zondag",
           "ma di wo do vr za zo"),
    "sv": ("januari februari mars april maj juni juli augusti september oktober november december",
           "jan. feb. mars apr. maj juni juli aug. sep. okt. nov. dec.",
           "måndag tisdag onsdag torsdag fredag lördag söndag", "mån tis ons tors fre lör sön"),
    "pl": ("stycznia lutego marca kwietnia maja czerwca lipca sierpnia września października listopada grudnia",
           "sty lut mar kwi maj cze lip sie wrz paź lis gru",
           "poniedziałek wtorek środa czwartek piątek sobota niedziela",
           "pon. wt. śr. czw. pt. sob. niedz."),
    "tr": ("Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık",
           "Oca Şub Mar Nis May Haz Tem Ağu Eyl Eki Kas Ara", "Pazartesi Salı Çarşamba Perşembe Cuma Cumartesi Pazar",
           "Pzt Sal Çar Per Cum Cmt Paz"),
    "uk": ("січня лютого березня квітня травня червня липня серпня вересня жовтня листопада грудня",
           "січ. лют. бер. квіт. трав. черв. лип. серп. вер. жовт. лист. груд.",
           "понеділок вівторок середа четвер пʼятниця субота неділя", "пн вт ср чт пт сб нд"),
}
_ALONE = {  # a month named without its day
    "ru": "январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь",
    "pl": "styczeń luty marzec kwiecień maj czerwiec lipiec sierpień wrzesień październik listopad grudzień",
    "uk": "січень лютий березень квітень травень червень липень серпень вересень жовтень листопад грудень"}
_ASIA = {"ja": ("年", "月", "日", "月火水木金土日", "曜日"), "zh": ("年", "月", "日", "一二三四五六日", ""),
         "ko": ("년 ", "월 ", "일", "월화수목금토일", "요일")}


class Country:
    """The way one country writes. ``date``: a date in numbers; ``words``: one with the month's name; ``week``: where
    the day of the week goes; ``at``: between a long date and the time, ``join``: between any other; ``half``: the marks
    of a twelve-hour clock, if it has one; ``marks``: between thousands and before the fraction; ``money``: where the
    sign of a currency goes; ``few``: four digits are not parted."""

    def __init__(self, date: str, words: str, week: str = "{w}, {x}", at: str = ", ", join: str = ", ",
                 half: tuple[str, str] | None = None, marks: str = ",.", money: str = "{s}{n}", few: bool = False,
                 short: str = "", clock: str = ":", percent: str = "{n}%", day_month: str = "") -> None:
        self.date, self.words, self.week, self.at, self.join, self.half = date, words, week, at, join, half
        self.marks, self.money, self.few, self.short, self.clock = marks, money, few, short or date, clock
        self.percent, self.day_month = percent, day_month


_AM, _am, _dots = ("AM", "PM"), ("am", "pm"), ("a.m.", "p.m.")
_AFTER, _PERCENT = "{n}\u00a0{s}", "{n}\u00a0%"
_EN = Country("{m}/{d}/{y}", "{M} {d}, {y}", at=" at ", half=_AM, short="{m}/{d}/{yy}")
_COUNTRIES = {
    "en": _EN, "en-US": _EN, "en-GB": Country("{dd}/{mm}/{y}", "{d} {M} {y}", "{w}, {x}", " at "),
    "en-IN": Country("{d}/{m}/{y}", "{d} {M} {y}", at=" at ", half=_am, marks="i.", short="{dd}/{mm}/{yy}"),
    "en-AU": Country("{dd}/{mm}/{y}", "{d} {M} {y}", at=" at ", half=_am, short="{d}/{m}/{yy}"),
    "en-CA": Country("{y}-{mm}-{dd}", "{M} {d}, {y}", at=" at ", half=_dots),
    "en-NZ": Country("{d}/{mm}/{y}", "{d} {M} {y}", at=" at ", half=_am, short="{d}/{mm}/{yy}"),
    "ru": Country("{dd}.{mm}.{y}", "{d} {M} {y} г.", at=" в ", marks="\u00a0,", money=_AFTER, percent=_PERCENT),
    "uk": Country("{dd}.{mm}.{y}", "{d} {M} {y} р.", at=" о ", marks="\u00a0,", money=_AFTER, short="{dd}.{mm}.{yy}"),
    "de": Country("{d}.{m}.{y}", "{d}. {M} {y}", at=" um ", marks=".,", money=_AFTER, percent=_PERCENT,
                  short="{dd}.{mm}.{yy}", day_month="{d}.{m}."),
    "fr": Country("{dd}/{mm}/{y}", "{d} {M} {y}", "{w} {x}", " à ", " ", marks="\u202f,", money=_AFTER,
                  percent=_PERCENT),
    "es": Country("{d}/{m}/{y}", "{d} de {M} de {y}", at=", ", marks=".,", money=_AFTER, few=True, percent=_PERCENT,
                  short="{d}/{m}/{yy}"),
    "es-MX": Country("{d}/{m}/{y}", "{d} de {M} de {y}", at=", ", half=_dots, short="{dd}/{mm}/{yy}"),
    "it": Country("{dd}/{mm}/{y}", "{d} {M} {y}", "{w} {x}", " alle ore ", marks=".,", money=_AFTER, few=True,
                  short="{dd}/{mm}/{yy}"),
    "pt": Country("{dd}/{mm}/{y}", "{d} de {M} de {y}", at=" às ", marks=".,", money="{s}\u00a0{n}"),
    "id": Country("{d}/{m}/{y}", "{d} {M} {y}", at=" pukul ", marks=".,", clock=".", short="{dd}/{mm}/{yy}"),
    "nl": Country("{d}-{m}-{y}", "{d} {M} {y}", "{w} {x}", " om ", marks=".,", money="{s}\u00a0{n}",
                  short="{dd}-{mm}-{y}"),
    "sv": Country("{y}-{mm}-{dd}", "{d} {M} {y}", "{w} {x}", " kl. ", " ", marks="\u00a0,", money=_AFTER,
                  percent=_PERCENT,
                  day_month="{d}/{m}"),
    "pl": Country("{d}.{mm}.{y}", "{d} {M} {y}", at=" ", marks="\u00a0,", money=_AFTER, few=True),
    "tr": Country("{dd}.{mm}.{y}", "{d} {M} {y}", "{x} {w}", " ", " ", marks=".,", percent="%{n}", short="{d}.{mm}.{y}",
                  day_month="{dd}/{mm}"),
    "ja": Country("{y}/{m}/{d}", "", at=" ", join=" ", short="{y}/{mm}/{dd}"),
    "zh": Country("{y}/{m}/{d}", "", at=" ", join=" "), "ko": Country("{y}. {m}. {d}.", "", at=" ", join=" ",
                                                                   half=("오전", "오후"), short="{yy}. {m}. {d}."),
}


def country(tag: str) -> Country:
    return _COUNTRIES.get(tag) or _COUNTRIES.get(tag.split("-")[0].lower()) or _EN


def names(tag: str) -> tuple[list[str], list[str], list[str], list[str]]:
    made = _NAMES.get(tag.split("-")[0].lower(), _NAMES["en"])
    return tuple(x.split() for x in made)  # type: ignore[return-value]


def month_alone(tag: str, month: int) -> str:
    lang = tag.split("-")[0].lower()
    return (_ALONE[lang] if lang in _ALONE else _NAMES.get(lang, _NAMES["en"])[0]).split()[month - 1]


def options(value: Any) -> dict[str, Any]:
    return {k: v for k, v in value.items() if v is not undefined} if isinstance(value, dict) else {}


def tag_of(value: Any, default: str) -> str:
    value = value[0] if isinstance(value, list) and value else value
    if not isinstance(value, str) or value == "default":
        return default or "en-US"
    if not re.fullmatch(r"[A-Za-z]{2,3}(?:[-_]\w+)*", value):
        raise error("RangeError", f"Incorrect locale information provided: {value[:40]}")
    return value.replace("_", "-")


# -- dates -------------------------------------------------------------------------------------------------------------
ASKED = ("weekday", "era", "year", "month", "day", "dayPeriod", "hour", "minute", "second", "fractionalSecondDigits",
         "dateStyle", "timeStyle")
DAYS, CLOCK = ("weekday", "year", "month", "day", "dateStyle", "timeStyle"), ("hour", "minute", "second", "dateStyle",
                                                                              "timeStyle")
_WHOLE = {"year": "numeric", "month": "numeric", "day": "numeric"}
_STYLES = {"full": {"weekday": "long", "year": "numeric", "month": "long", "day": "numeric"},
           "long": {"year": "numeric", "month": "long", "day": "numeric"},
           "medium": {"year": "numeric", "month": "short", "day": "numeric"}, "short": {}}


def date_text(t: datetime, tag: str, how: dict[str, Any]) -> str:
    """A moment on a clock written the way of a country, with the parts that are asked for. ``_date``, ``_time``: the
    usual ones of a date, of a time."""
    c, lang = country(tag), tag.split("-")[0].lower()
    style, clock = how.get("dateStyle"), how.get("timeStyle")
    parts = {k: to_str(how[k]) if how.get(k) else "" for k in ASKED}
    if style:
        parts.update(_STYLES[to_str(style)])
    if clock:
        parts.update({"hour": "numeric", "minute": "2-digit", **({} if clock == "short" else {"second": "2-digit"})})
    if how.get("_date"):
        parts.update(_WHOLE)
    if how.get("_time"):
        parts.update({"hour": "numeric", "minute": "2-digit", "second": "2-digit"})
    if style == "short" or style == "medium" and lang in ("de", "ja", "ko"):
        day = _numbers(c.short if style == "short" else {"de": "{dd}.{mm}.{y}", "ja": "{y}/{mm}/{dd}"}.get(lang,
                                                                                                           c.date), t)
    elif parts["month"] in ("long", "short", "narrow") or parts["weekday"] and parts["month"]:
        day = _in_words(parts, t, tag, lang, c, bool(style))
    else:
        day = _in_numbers(parts, t, tag, lang, c, plain=bool(how.get("_date")))
    in_words = bool(parts["weekday"] or parts["month"] in ("long", "short"))
    time_ = _clock(parts, t, tag, lang, c, how, bool(clock), words=in_words)
    zone = how.get("timeZoneName") or ("short" if clock in ("full", "long") else None)
    if zone:
        time_ = f"{time_} {zone_text(t, to_str(zone))}".strip() if time_ else ""
        day = day if time_ else f"{day}, {zone_text(t, to_str(zone))}"
    if not day or not time_:
        return day or time_
    long_ = parts["month"] == "long"
    at = " a las " if long_ and lang == "es" and not style else c.at if long_ else \
        " " if "_time" in how and parts["weekday"] and not (parts["year"] or parts["month"] or parts["day"]) else \
        " " if lang in ("fr",) and parts["month"] not in ("short", "narrow") else ", " if lang == "fr" else c.join
    return day + at + time_


def _numbers(pattern: str, t: datetime) -> str:
    return pattern.format(y=t.year, yy=f"{t.year % 100:02d}", m=t.month, mm=f"{t.month:02d}", d=t.day,
                          dd=f"{t.day:02d}")


def _in_numbers(p: dict[str, str], t: datetime, tag: str, lang: str, c: Country, *, plain: bool) -> str:
    week = _weekday(p["weekday"], t, tag, lang)
    if not (p["year"] or p["month"] or p["day"]):
        return week
    pattern = c.date
    if not p["year"] and p["month"] and p["day"] and c.day_month:
        pattern = c.day_month
    if not plain or not (p["year"] and p["month"] and p["day"]):
        if p["month"] == "2-digit":
            pattern = re.sub(r"\{m\}", "{mm}", pattern)
        if p["day"] == "2-digit":
            pattern = re.sub(r"\{d\}", "{dd}", pattern)
        if p["year"] == "2-digit":
            pattern = pattern.replace("{y}", "{yy}")
        if pattern is not c.day_month:
            pattern = _only(pattern, [k for name, k in (("year", "y"), ("month", "m"), ("day", "d")) if p[name]])
            pattern += "." if lang == "ko" else ""
    made = _numbers(pattern, t)
    return c.week.format(w=week, x=made) if week else made


def _only(pattern: str, kept: list[str]) -> str:
    """The parts of a date that are asked for, with the marks that stand between them."""
    out = ""
    for mark, part in re.findall(r"([^{}]*)\{(\w+)\}", pattern):
        if part[0] in kept or part == "M" and "m" in kept:
            out += (mark if out else "") + "{" + part + "}"
    return out


def _weekday(how: str, t: datetime, tag: str, lang: str) -> str:
    if not how:
        return ""
    if lang in _ASIA:
        one, more = _ASIA[lang][3][t.weekday()], _ASIA[lang][4]
        return ("星期" + one if how == "long" else "周" + one) if lang == "zh" else one + more if how == "long" else one
    _, _, long_, short = names(tag)
    word = {"short": short, "narrow": [d[0].upper() for d in long_]}.get(how, long_)[t.weekday()]
    return word + "." if lang == "de" and how == "short" else word


def _in_words(p: dict[str, str], t: datetime, tag: str, lang: str, c: Country, styled: bool) -> str:
    week = _weekday(p["weekday"], t, tag, lang)
    if lang in _ASIA:
        y, m, d, _, _ = _ASIA[lang]
        made = "".join(f"{n}{sign}" for n, sign, how in ((t.year, y, p["year"]), (t.month, m, p["month"]),
                                                         (t.day, d, p["day"])) if how).strip()
        if not week:
            return made
        if lang == "ko":
            return f"{made} {week}" if p["weekday"] == "long" else f"{made} ({week})"
        return f"{made}({week})" if lang == "ja" and p["weekday"] != "long" else made + week
    months, short, _, _ = names(tag)
    if p["month"] in ("numeric", "2-digit"):
        made = _in_numbers({**p, "weekday": ""}, t, tag, lang, c, plain=False)
        return c.week.format(w=week, x=made) if week else made
    if p["month"] == "long":
        month = months[t.month - 1] if p["day"] else month_alone(tag, t.month)
    else:
        month = short[t.month - 1] if p["month"] == "short" else months[t.month - 1][0].upper()
        month = "Sept" if tag in ("en-GB", "en-AU", "en-IN") and month == "Sep" else month
        month = "June" if tag == "en-AU" and month == "Jun" else "July" if tag == "en-AU" and month == "Jul" else month
    pattern = c.words
    if lang == "es" and p["month"] == "short":
        pattern = "{d} {M} {y}"
    if not p["year"] or not p["day"]:
        pattern = _only(pattern, [k for name, k in (("year", "y"), ("month", "M"), ("day", "d")) if p[name]]) + \
            pattern.rpartition("}")[2] * bool(p["year"])
        pattern = pattern.replace("{M}, {y}", "{M} {y}")
    if tag == "es-MX" and p["month"] == "short" and not p["year"] and p["day"]:
        pattern = "{d} de {M}" if week else "{d}-{M}"
    made = pattern.format(M=month, d=f"{t.day:02d}" if p["day"] == "2-digit" or lang == "id" and styled and week
                          else t.day,
                          y=f"{t.year % 100:02d}" if p["year"] == "2-digit" else t.year)
    if not week:
        return made
    how = c.week
    if tag == "en-GB" and p["weekday"] == "short" or tag == "en-AU" and p["month"] == "long" and not styled:
        how = "{w} {x}"
    if tag == "es-MX" and p["month"] == "short" and not p["year"]:
        how = "{w} {x}"
    return how.format(w=week, x=made)


def _clock(p: dict[str, str], t: datetime, tag: str, lang: str, c: Country, how: dict[str, Any], styled: bool, *,
           words: bool) -> str:
    if not (p["hour"] or p["minute"] or p["second"]):
        return ""
    half = truthy(how["hour12"]) if "hour12" in how else to_str(how["hourCycle"]) in ("h11",
                                                                                      "h12") if "hourCycle" in how \
        else c.half is not None
    out = []
    if p["hour"]:
        h = (t.hour % 12 or 12) if half else t.hour
        single = half or lang in ("es", "ja") or words and not styled and "_time" not in how
        if p["hour"] == "2-digit" or not single or not p["minute"] and lang not in ("ru", "es", "it", "uk", "ja",
                                                                                    "zh") and not half:
            out.append(f"{h:02d}")
        else:
            out.append(str(h))
    if p["minute"]:
        out.append(f"{t.minute:02d}" if p["hour"] or p["second"] else str(t.minute))
    if p["second"]:
        out.append(f"{t.second:02d}" if p["minute"] else str(t.second))
    text = c.clock.join(out)
    if p["fractionalSecondDigits"]:
        text += "." + f"{t.microsecond // 1000:03d}"[: to_int(how["fractionalSecondDigits"])]
    if half and p["hour"]:
        am, pm = c.half or (_am if tag == "en-GB" else _AM)
        text = f"{pm if t.hour > 11 else am} {text}" if lang == "ko" else f"{text} {pm if t.hour > 11 else am}"
    return text


def offset_minutes(t: datetime) -> int:
    return int((t.utcoffset() or timedelta()).total_seconds() // 60)


_ZONES = {"UTC": "Coordinated Universal Time", "GMT": "Greenwich Mean Time", "CET": "Central European Standard Time",
          "CEST": "Central European Summer Time", "EET": "Eastern European Standard Time",
          "EEST": "Eastern European Summer Time", "EST": "Eastern Standard Time", "EDT": "Eastern Daylight Time",
          "CST": "Central Standard Time", "CDT": "Central Daylight Time", "MST": "Mountain Standard Time",
          "MDT": "Mountain Daylight Time", "PST": "Pacific Standard Time", "PDT": "Pacific Daylight Time",
          "MSK": "Moscow Standard Time", "IST": "India Standard Time", "JST": "Japan Standard Time"}


def zone_text(t: datetime, how: str) -> str:
    off, name = offset_minutes(t), t.tzname() or ""
    if how == "long":
        return _ZONES.get(name, name)
    if name in ("UTC", "GMT") or not off:
        return name if name in ("UTC", "GMT") else "UTC"
    if name in ("EST", "EDT", "CST", "CDT", "MST", "MDT", "PST", "PDT"):
        return name
    return f"GMT{'-' if off < 0 else '+'}{abs(off) // 60}" + (f":{abs(off) % 60:02d}" if off % 60 else "")


# -- numbers -----------------------------------------------------------------------------------------------------------
_SIGNS = {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥", "INR": "₹", "CNY": "CN¥", "BRL": "R$", "KRW": "₩", "ILS": "₪",
          "VND": "₫", "CAD": "CA$", "AUD": "A$", "MXN": "MX$", "NZD": "NZ$", "HKD": "HK$", "TWD": "NT$"}
_OWN = {("ru", "RUB"): "₽", ("ru", "UAH"): "₴", ("uk", "UAH"): "₴", ("uk", "USD"): "USD", ("uk", "EUR"): "EUR",
        ("ja", "JPY"): "￥", ("zh", "CNY"): "¥", ("en-CA", "CAD"): "$", ("en-CA", "USD"): "US$", ("en-GB", "USD"): "US$",
        ("en-AU", "AUD"): "$", ("en-AU", "USD"): "USD", ("en-AU", "EUR"): "EUR", ("id", "IDR"): "Rp",
        ("pl", "PLN"): "zł",
        ("tr", "TRY"): "₺", ("es-MX", "MXN"): "$", ("es-MX", "USD"): "USD", ("es-MX", "EUR"): "EUR",
        ("es", "USD"): "US$",
        ("fr", "USD"): "$US", ("it", "USD"): "USD", ("pt", "USD"): "US$", ("id", "USD"): "US$", ("nl", "USD"): "US$",
        ("sv", "USD"): "US$", ("sv", "SEK"): "kr", ("pl", "USD"): "USD", ("zh", "USD"): "US$", ("ko", "USD"): "US$",
        ("fr", "GBP"): "£GB", ("en-NZ", "NZD"): "$", ("en-GB", "JPY"): "JP¥", ("en-IN", "JPY"): "JP¥",
        ("id", "JPY"): "JP¥",
        **{(lang, "JPY"): "JPY" for lang in ("fr", "es", "it", "en-AU", "es-MX", "pl", "sv")}}
_NARROW = {"CAD": "$", "AUD": "$", "MXN": "$", "NZD": "$", "HKD": "$", "TWD": "$", "CNY": "¥", "RUB": "₽", "UAH": "₴",
           "PLN": "zł",
           "TRY": "₺", "USD": "$", "SEK": "kr", "NOK": "kr", "DKK": "kr", "IDR": "Rp"}
_SHORT = {"en": ("T", "B", "M", "K"), "en-GB": ("tn", "bn", "m", "k"), "ru": ("\u00a0трлн", "\u00a0млрд", "\u00a0млн",
                                                                              "\u00a0тыс."),
          "de": ("\u00a0Bio.", "\u00a0Mrd.", "\u00a0Mio.", ""), "fr": ("\u00a0Bn", "\u00a0Md", "\u00a0M", "\u00a0k"),
          "pt": ("\u00a0tri", "\u00a0bi", "\u00a0mi", "\u00a0mil"), "id": ("\u00a0T", "\u00a0M", "\u00a0jt",
                                                                           "\u00a0rb")}
_NO_CENTS = ("JPY", "KRW", "VND", "CLP", "ISK", "XAF", "XOF", "PYG", "UGX")
_UNITS = {"kilobyte": "kB", "megabyte": "MB", "gigabyte": "GB", "byte": "byte", "kilometer": "km", "meter": "m",
          "celsius": "°C",
          "percent": "%", "kilogram": "kg", "gram": "g", "liter": "L", "second": "sec", "minute": "min", "hour": "hr",
          "day": "day"}


def number_text(x: Any, locale: Any, how_: Any, default: str = "en-US") -> str:
    """A number written the way of a country."""
    how, tag = options(how_), tag_of(locale, default)
    c, lang = country(tag), tag.split("-")[0].lower()
    if x != x:
        return "NaN"
    group, point = ("’", ".") if tag == "de-CH" else ("\u00a0", ",") if tag == "de-AT" else (c.marks[:-1], c.marks[-1])
    style, code = how.get("style"), to_str(how.get("currency", "")).upper()
    if style == "currency" and not code:
        raise error("TypeError", "Currency code is required with currency style.")
    cents = 0 if code in _NO_CENTS else 2
    small, big = (0, 0) if style == "percent" else (cents, cents) if style == "currency" else (0, 3)
    if "minimumFractionDigits" in how:
        small = to_int(how["minimumFractionDigits"])
        big = max(big, small)
    if "maximumFractionDigits" in how:
        big = to_int(how["maximumFractionDigits"])
        if big < small and "minimumFractionDigits" in how:
            raise error("RangeError", "maximumFractionDigits value is out of range.")
        small = min(small, big)
    compact, tail = how.get("notation") == "compact", ""
    if abs(x) == float("inf"):
        text = "∞"
    else:
        value = Decimal(repr(abs(x)) if type(x) is float else abs(x)) * (100 if style == "percent" else 1)
        if compact:
            for size, name in zip((10 ** 12, 10 ** 9, 10 ** 6, 10 ** 3),
                                  _SHORT.get(tag) or _SHORT.get(lang) or _SHORT["en"]):
                if value >= size:
                    value, tail = value / size, name
                    break
            if "maximumFractionDigits" not in how and "minimumFractionDigits" not in how:
                small, big = 0, 0 if value >= 100 else max(0, 1 - value.adjusted()) if value else 0
        if ("maximumSignificantDigits" in how or "minimumSignificantDigits" in how) and value:
            big = max(0, to_int(how.get("maximumSignificantDigits", 21)) - 1 - value.adjusted())
            small = max(0, to_int(how.get("minimumSignificantDigits", 1)) - 1 - value.adjusted())
        value = value.quantize(Decimal(1).scaleb(-min(big, 40)), rounding=ROUND_HALF_UP)
        whole, _, frac = f"{value:f}".partition(".")
        while len(frac) > small and frac.endswith("0"):
            frac = frac[:-1]
        whole = whole.rjust(to_int(how.get("minimumIntegerDigits", 1)), "0")
        if how.get("useGrouping") is not False and not ((c.few or compact) and len(whole) < 5):
            whole = _parted(whole, "," if group == "i" else group, indian=group == "i")
        text = whole + (point + frac if frac else "") + tail
    minus = "-" if x < 0 and re.search(r"[1-9∞]", text) else ""
    if lang == "sv" and minus:
        minus = "\u2212"
    if style == "percent":
        return c.percent.format(n=minus + text)
    if style == "currency":
        shown = how.get("currencyDisplay")
        sign = code if shown == "code" else _NARROW.get(code) or _SIGNS.get(code,
                                                                            code) if shown == "narrowSymbol" else \
            _OWN.get((tag, code)) or _OWN.get((lang, code)) or _SIGNS.get(code, code)
        if c.money.startswith("{n}"):
            return c.money.format(s=sign, n=minus + text)
        gap = "\u00a0" if sign.isalpha() and sign.isascii() and "\u00a0" not in c.money else ""
        return minus + c.money.format(s=sign + gap, n=text)
    if style == "unit":
        unit = to_str(how.get("unit", ""))
        return f"{minus}{text}{'' if unit in ('percent', 'celsius') else ' '}{_UNITS.get(unit, unit)}"
    return minus + text


def _parted(whole: str, mark: str, *, indian: bool = False) -> str:
    if indian and len(whole) > 3:
        head, last = whole[:-3], whole[-3:]
        return mark.join([head[max(0, i - 2):i] for i in range(len(head), 0, -2)][::-1]) + mark + last
    return mark.join([whole[max(0, i - 3):i] for i in range(len(whole), 0, -3)][::-1])
