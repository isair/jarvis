"""Bounded table comparison over observed rows. No app names or scorer inputs."""

import csv
import re
from dataclasses import dataclass
from datetime import time
from decimal import Decimal
from itertools import combinations


@dataclass(frozen=True)
class Metric:
    column: str
    operation: str
    other: str = ""


@dataclass(frozen=True)
class Query:
    target: str
    comparison: Metric
    group: str
    before: str


def normal(name):
    return re.sub(r"[\W_]+", "", name.casefold())


def split(line, sep):
    try:
        values = next(
            csv.reader([line], delimiter=sep, skipinitialspace=True, strict=True)
        )
    except (csv.Error, StopIteration) as exc:
        raise ValueError("Malformed row") from exc
    values = [value.strip() for value in values]
    if not all(values):
        raise ValueError("Empty cell")
    return values


def delimiter(header):
    options = [sep for sep in (",", "|", ";", "\t") if sep in header]
    if len(options) != 1:
        raise ValueError("Ambiguous delimiter")
    return options[0]


def columns(header):
    names = split(header, delimiter(header))
    keys = {normal(name) for name in names}
    if "" in keys or len(keys) != len(names):
        raise ValueError("Ambiguous column")
    return names


def minute(value):
    if not re.fullmatch(r"[0-9]{2}:[0-9]{2}", value):
        raise ValueError("Invalid time")
    parsed = time.fromisoformat(value)
    return parsed.hour * 60 + parsed.minute


def table(header, text):
    lines = text.splitlines()
    if len(lines) < 2 or lines[0] != header:
        raise ValueError("Unexpected header or empty table")
    sep = delimiter(header)
    names = columns(header)
    rows = []
    for line in lines[1:]:
        fields = dict(zip(names, split(line, sep), strict=True))
        rows.append((line, fields))
    if len(set(lines[1:])) != len(rows):
        raise ValueError("Duplicate record")
    return rows


def link(left, right):
    """Prefer a single shared heading. Renamed IDs need full, distinctive overlap."""

    def values(rows):
        return {name: {fields[name] for _, fields in rows} for name in rows[0][1]}

    a, b = values(left), values(right)
    pairs = [(x, y) for x in a for y in b if normal(x) == normal(y)]
    if not pairs:
        pairs = [
            (x, y)
            for x in a
            for y in b
            if a[x] == b[y]
            and len(a[x]) >= 2
            and all(
                any(c.isalpha() for c in key) and any(c.isdigit() for c in key)
                for key in a[x]
            )
        ]
    if not pairs:
        return None
    if len(pairs) != 1:
        raise ValueError("Ambiguous link")
    x, y = pairs[0]
    if a[x] != b[y] or len(a[x]) < min(len(left), len(right)):
        raise ValueError("Unmatched keys or many-to-many link")
    return x, y


def joined(tables):
    """Keep a source line for every app. Never drop unmatched facts."""
    edges = {}
    for a, b in combinations(sorted(tables), 2):
        keys = link(tables[a], tables[b])
        if keys:
            edges[a, b] = keys
    first = min(tables)
    seen = {first}
    rows = [{first: row} for row in tables[first]]
    while len(seen) < len(tables):
        for (a, b), (x, y) in edges.items():
            if (a in seen) != (b in seen):
                break
        else:
            return None
        if b in seen:
            a, b, x, y = b, a, y, x
        rows = [
            {**row, b: entry}
            for row in rows
            for entry in tables[b]
            if row[a][1][x] == entry[1][y]
        ]
        if len(rows) > max(map(len, tables.values())):
            raise ValueError("Multiplying joins")
        seen.add(b)
    if len(edges) != len(tables) - 1:
        raise ValueError("Ambiguous join path")
    return rows


def numbers(values):
    if all(re.fullmatch(r"[0-9]{2}:[0-9]{2}", v) for v in values):
        return [minute(v) for v in values]
    if not all(re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", v) for v in values):
        raise ValueError("Invalid measurement")
    return [Decimal(v) for v in values]


def reconcile(query, documents, headers):
    """Return only a uniquely supported original row, or request more evidence."""
    if query.target not in documents or len(documents) < 2:
        return None
    if not documents.keys() <= headers.keys():
        raise ValueError("Unexpected source")
    tables = {app: table(headers[app], documents[app]) for app in sorted(documents)}
    records = joined(tables)
    if not records:
        if len(tables) < len(headers):
            return None
        raise ValueError("Missing link")
    fields = [
        {key: value for app in sorted(record) for key, value in record[app][1].items()}
        for record in records
    ]
    metric = query.comparison
    if metric.column not in fields[0] or (
        metric.other and metric.other not in fields[0]
    ):
        return None
    scores = numbers([row[metric.column] for row in fields])
    if metric.operation == "over":
        limits = numbers([row[metric.other] for row in fields])
        if any(type(a) != type(b) for a, b in zip(scores, limits)):
            raise ValueError("Incompatible measurements")
        scores = [a - b for a, b in zip(scores, limits)]
    if query.before != "none":
        clocks = [key for key in fields[0] if any(":" in row[key] for row in fields)]
        if not clocks:
            return None
        if len(clocks) != 1:
            raise ValueError("Ambiguous clock")
        times = [minute(row[clocks[0]]) for row in fields]
        cutoff = minute(query.before)
    candidates = [
        i
        for i, row in enumerate(fields)
        if (query.group == "all" or query.group in row.values())
        and (query.before == "none" or times[i] < cutoff)
    ]
    if not candidates:
        return None
    if metric.operation == "over":
        winners = [i for i in candidates if scores[i] > 0]
    elif metric.operation in ("max", "min"):
        rank = max if metric.operation == "max" else min
        best = rank(scores[i] for i in candidates)
        winners = [i for i in candidates if scores[i] == best]
    else:
        raise ValueError("Unsupported comparison")
    if len(winners) != 1:
        raise ValueError("No unique match")
    winner = winners[0]
    return {
        "row": records[winner][query.target][0],
        "linked": fields[winner],
        "compared": [fields[i] for i in candidates],
    }
