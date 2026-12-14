#!/usr/bin/env python3
"""Merge DAP session logs from several sources into one chronological timeline.

Stdlib only, so it runs with any Python 3.11+ without the project virtualenv.

Inputs (all optional, repeatable):
    --dws FILE: `gcloud logging read --format json` output (JSON array).
    --kibana LABEL=FILE: Kibana/Elasticsearch export as a JSON array, NDJSON, or a raw `_search`
        response. LABEL names the source, e.g. rails or workhorse.
    --job-trace FILE: raw CI job trace (`glab api .../jobs/<id>/trace`).

Example:
    merge_timeline.py --dws dws.json --kibana rails=rails.json --job-trace job-123.log --min-level warning
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

_LEVELS = {
    "debug": 10,
    "info": 20,
    "warning": 30,
    "warn": 30,
    "error": 40,
    "critical": 50,
    "fatal": 50,
}

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SECTION_RE = re.compile(r"section_(?:start|end):\d+:[^\r\n]*\r?")
# GitLab job trace line: `<RFC3339>Z <2 hex stream><O|E><' ' or '+'><text>`; `+` marks a continuation.
_TRACE_LINE_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z) [0-9a-f]{2}[OE](?:[ +]|$)(.*)$"
)
_KIBANA_DISPLAY_RE = re.compile(r"^[A-Z][a-z]{2} \d{1,2}, \d{4} @ ")
_FRACTION_RE = re.compile(r"(\.\d{6})\d+")
# Logs and traces can hold customer data and secrets; redact before anything is printed.
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_IPV4_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")
_IPV6_RE = re.compile(r"\b(?:[0-9a-fA-F]{1,4}:){3,7}[0-9a-fA-F]{1,4}\b")
# Compressed form with `::`, e.g. `fe80::1` or `::1`. The lookarounds keep `Ai::Duo` intact.
_HEX_GROUPS = r"[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{1,4}){0,6}"
_IPV6_COMPRESSED_RE = re.compile(
    rf"(?<![\w:])(?:{_HEX_GROUPS}::(?:{_HEX_GROUPS})?|::{_HEX_GROUPS})(?![\w:])"
)
_PEM_RE = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)",
    re.DOTALL,
)
_JWT_RE = re.compile(r"\beyJ[\w-]+\.[\w-]+\.[\w-]+")
# The value must look like a credential (8+ characters with a digit or `=+/`), so
# prose such as `Basic authentication failed` is left alone.
_AUTH_SCHEME_RE = re.compile(r"\b(Bearer|Basic)\s+(?=[\w.~+/=-]*[\d=+/])[\w.~+/=-]{8,}")
# `password=x`, `API_KEY: x`, `"client_secret": "x"`. The key must end right before
# the separator, so `max_tokens=4096` is left alone.
_SECRET_ASSIGNMENT_RE = re.compile(
    r"\b([\w-]*(?:password|passwd|secret|token|api[_-]?key|access[_-]?key))"
    r"([\"']?\s*[:=]\s*[\"']?)[^\s\"'&,;]+",
    re.IGNORECASE,
)
_TOKEN_RE = re.compile(
    r"\b(?:glpat|gldt|glrt|glcbt|glft|glimt|glagent|gloas)-[\w-]+|\b[A-Za-z0-9_-]{32,}\b"
)
MAX_KIBANA_TEXT = 200
# Conservative on purpose: CI scripts echo words like "failed" or "error=0" constantly.
_TRACE_ERROR_RE = re.compile(
    r"^ERROR:|^Traceback \(most recent call last\)|^[\w.]*(?:Error|Exception)(?::|$)|\[(?:error|fatal)\]",
    re.IGNORECASE,
)
_TRACE_WARNING_RE = re.compile(r"^WARNING:|\[warn(?:ing)?\]", re.IGNORECASE)


class InputError(Exception):
    """An input file cannot be read or parsed."""


def redact(text: str, limit: int | None = MAX_KIBANA_TEXT) -> str:
    """Strip query strings and mask secrets, emails and IPs.

    Masks private keys, JWTs, `Bearer`/`Basic` values, secret assignments, GitLab
    tokens and long token-like strings. Best effort: usernames, project paths and
    secrets in other shapes pass through.

    Args:
        text: Message text from any source.
        limit: Maximum length of the result, or None for no cap.

    Returns:
        The redacted text, truncated with `...` when it exceeds `limit`.
    """
    text = _PEM_RE.sub("<private-key>", text)
    text = _JWT_RE.sub("<token>", text)
    text = _AUTH_SCHEME_RE.sub(r"\1 <token>", text)
    text = _SECRET_ASSIGNMENT_RE.sub(r"\1\2<redacted>", text)
    text = re.sub(r"\?\S*", "?<query>", text)
    for pattern, tag in (
        (_EMAIL_RE, "<email>"),
        (_IPV4_RE, "<ip>"),
        (_IPV6_RE, "<ip>"),
        (_IPV6_COMPRESSED_RE, "<ip>"),
        (_TOKEN_RE, "<token>"),
    ):
        text = pattern.sub(tag, text)
    return text if limit is None or len(text) <= limit else text[:limit] + "..."


@dataclass
class Event:
    """One log entry from any source, normalized for the timeline."""

    timestamp: datetime
    source: str
    level: str
    message: str
    correlation_id: str | None = None


def parse_ts(value: Any) -> datetime | None:
    """Parse a log timestamp into an aware UTC datetime.

    Accepts RFC 3339 / ISO 8601 (nanoseconds are truncated), zone-less ISO times
    (read as UTC), and the Kibana CSV display format (read as UTC).

    Args:
        value: The raw timestamp value.

    Returns:
        The parsed datetime, or None when the value is missing or unparsable.
    """
    if not isinstance(value, str) or not value:
        return None
    # gcloud emits nanoseconds; datetime supports microseconds.
    # The Cloud Logging console CSV export prefixes values with `'`.
    value = _FRACTION_RE.sub(r"\1", value.strip().lstrip("'"))
    try:
        if _KIBANA_DISPLAY_RE.match(value):
            # Kibana CSV date format, e.g. `Oct 6, 2026 @ 02:11:49.746`, in the Kibana time zone.
            parsed = datetime.strptime(value, "%b %d, %Y @ %H:%M:%S.%f")
        else:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    # Rails `json.time` carries no zone; GitLab logs it in UTC.
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def dig(doc: dict[str, Any], dotted: str) -> Any:
    """Resolve `a.b.c` against nested dicts or flat dotted keys (Kibana CSV/flattened exports)."""
    if dotted in doc:
        return doc[dotted]
    current: Any = doc
    for part in dotted.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def first(doc: dict[str, Any], *keys: str) -> Any:
    """Return the first non-empty value among `keys`, skipping `-` and `(blank)`."""
    for key in keys:
        value = dig(doc, key)
        if value not in (None, "", "-", "(blank)"):
            return value
    return None


def _status_level(status: Any) -> str | None:
    """Level implied by an HTTP status; CSV exports give it as a string."""
    try:
        code = int(status)
    except (TypeError, ValueError):
        return None
    if code >= 500:
        return "error"
    return "warning" if code >= 400 else None


def _timing(doc: dict[str, Any]) -> list[str]:
    """Durations and the Workhorse action error: the numbers that explain a timeout."""
    parts = []
    for key in (
        "json.duration_s",
        "json.duration_ms",
        "json.queue_duration_s",
        "json.db_duration_s",
    ):
        value = first(doc, key)
        if value is not None:
            parts.append(f"{key.removeprefix('json.')}={value}")
    action_error = first(doc, "json.action_error")
    if action_error is not None:
        parts.append(f"action_error={action_error}")
    return parts


def _unquote(key: str, value: str) -> str:
    # Only identifier columns carry the console's `'` prefix; keep quotes in messages.
    return (
        value.lstrip("'")
        if key.endswith(("timestamp", "time", "correlation_id"))
        else value
    )


def load_json_docs(path: Path) -> list[dict[str, Any]]:
    """Load log documents from a JSON array, NDJSON, `_search` response or CSV file.

    Args:
        path: The input file.

    Returns:
        One dict per document, with Elasticsearch `_source` unwrapped.

    Raises:
        InputError: The file is missing, unreadable, or has a line that is not JSON.
    """
    try:
        return _load_docs(path)
    except OSError as error:
        raise InputError(f"{path}: {error.strerror or error}") from error


def _load_docs(path: Path) -> list[dict[str, Any]]:
    if path.suffix == ".csv":
        # Kibana Discover CSV: flat dotted column names, empty cells dropped.
        csv.field_size_limit(sys.maxsize)
        with path.open(newline="", encoding="utf-8") as handle:
            return [
                {
                    key: _unquote(key, value)
                    for key, value in row.items()
                    if key and value
                }
                for row in csv.DictReader(handle)
            ]
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = []
        for number, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as error:
                # Name the line only; its content can hold customer data.
                raise InputError(
                    f"{path}:{number}: not valid JSON ({error.msg})"
                ) from error

    if isinstance(data, dict):
        # Elasticsearch `_search` response, optionally wrapped by Kibana's Inspect panel.
        hits = dig(data, "hits.hits") or dig(data, "rawResponse.hits.hits")
        data = hits if isinstance(hits, list) else [data]

    return [doc.get("_source", doc) for doc in data if isinstance(doc, dict)]


def dws_events(path: Path) -> Iterator[Event]:
    """Yield redacted events from `gcloud logging read --format json` output."""
    for entry in load_json_docs(path):
        payload = entry.get("jsonPayload") or {}
        ts = parse_ts(entry.get("timestamp")) or parse_ts(payload.get("timestamp"))
        if ts is None:
            continue
        message = first(payload, "message", "event") or ""
        exception = payload.get("exception")
        if exception:
            message = f"{message}\n{exception}"
        yield Event(
            timestamp=ts,
            source="dws",
            level=str(payload.get("level") or entry.get("severity") or "info").lower(),
            message=redact(str(message), limit=None),
            correlation_id=payload.get("correlation_id"),
        )


def kibana_events(label: str, path: Path) -> Iterator[Event]:
    """Yield redacted events from a Kibana export, labelled with `label`.

    The HTTP status can raise the level (a Rails 500 is logged as `INFO`), never lower it.
    """
    for doc in load_json_docs(path):
        ts = parse_ts(first(doc, "json.time", "@timestamp", "time", "timestamp"))
        if ts is None:
            continue
        status = first(doc, "json.status", "json.status_code", "status")
        level = str(
            first(doc, "json.severity", "json.level", "severity", "level") or "info"
        ).lower()
        # Rails logs `severity: INFO` for a 500, so the status can only raise the level.
        status_level = _status_level(status)
        if status_level and _LEVELS[status_level] > _LEVELS.get(level, 20):
            level = status_level
        parts = [
            first(doc, "json.method", "method"),
            first(doc, "json.path", "json.uri", "json.class", "path", "uri"),
            status,
            *_timing(doc),
            first(doc, "json.job_status"),
            first(doc, "json.exception.class"),
            first(
                doc,
                "json.exception.message",
                "json.error",
                "json.msg",
                "json.message",
                "message",
            ),
        ]
        yield Event(
            timestamp=ts,
            source=label,
            level=level,
            message=redact(
                " ".join(str(part) for part in parts if part not in (None, ""))
            ),
            correlation_id=first(doc, "json.correlation_id", "correlation_id"),
        )


def job_trace_events(path: Path) -> Iterator[Event]:
    """Yield redacted events from a raw CI job trace, one per timestamped line.

    A private key printed across several lines becomes one `<private-key>` event.

    Raises:
        InputError: The file is missing or unreadable.
    """
    label = f"ci:{path.stem}"
    try:
        with path.open(encoding="utf-8", errors="replace", newline="") as handle:
            text = handle.read()
    except OSError as error:
        raise InputError(f"{path}: {error.strerror or error}") from error
    in_private_key = False
    # Split only on LF so output rewritten with CR keeps its timestamp header.
    for raw in text.split("\n"):
        match = _TRACE_LINE_RE.match(raw)
        if not match:
            continue
        ts = parse_ts(match.group(1))
        # CR replaces earlier progress output; rstrip also handles CRLF input.
        message = match.group(2).rstrip("\r").split("\r")[-1]
        line = _SECTION_RE.sub("", _ANSI_RE.sub("", message)).strip()
        if in_private_key:
            in_private_key = "PRIVATE KEY-----" not in line or "-----END" not in line
            continue
        if (
            "-----BEGIN" in line
            and "PRIVATE KEY-----" in line
            and "-----END" not in line
        ):
            in_private_key = True
        if ts is None or not line:
            continue
        yield Event(
            timestamp=ts,
            source=label,
            level=trace_level(line),
            message=redact(line, limit=None),
        )


def trace_level(text: str) -> str:
    """Classify a CI trace line as `error`, `warning` or `info`."""
    if _TRACE_ERROR_RE.search(text):
        return "error"
    if _TRACE_WARNING_RE.search(text):
        return "warning"
    return "info"


def kibana_arg(value: str) -> tuple[str, Path]:
    """Parse a `--kibana LABEL=FILE` argument."""
    label, sep, path = value.partition("=")
    if not sep or not label or not path:
        raise argparse.ArgumentTypeError(
            "expected LABEL=FILE, e.g. rails=/tmp/rails.json"
        )
    return label, Path(path)


def render(events: Iterable[Event], output_format: str) -> Iterator[str]:
    """Format events as `text` lines or `jsonl` records."""
    for event in events:
        if output_format == "jsonl":
            record = asdict(event)
            record["timestamp"] = event.timestamp.isoformat()
            yield json.dumps(record)
            continue
        correlation = f" [{event.correlation_id}]" if event.correlation_id else ""
        yield (
            f"{event.timestamp.strftime('%Y-%m-%dT%H:%M:%S.%fZ')} "
            f"{event.source:<12} {event.level.upper():<8}{correlation} "
            # Keep one timestamped line per event; indent continuation lines.
            f"{event.message.replace(chr(10), chr(10) + '    ')}"
        )


def main(argv: list[str] | None = None) -> int:
    """Run the CLI.

    Args:
        argv: Command-line arguments, or None to read `sys.argv`.

    Returns:
        0 on success, 1 when no events were found, 2 when an input cannot be read.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dws", type=Path, action="append", default=[])
    parser.add_argument("--kibana", type=kibana_arg, action="append", default=[])
    parser.add_argument("--job-trace", type=Path, action="append", default=[])
    parser.add_argument(
        "--min-level",
        choices=["debug", "info", "warning", "error"],
        default="debug",
        help="drop events below this level (CI trace lines count as info unless they look like errors)",
    )
    parser.add_argument("--format", choices=["text", "jsonl"], default="text")
    args = parser.parse_args(argv)

    events: list[Event] = []
    try:
        for path in args.dws:
            events.extend(dws_events(path))
        for label, path in args.kibana:
            events.extend(kibana_events(label, path))
        for path in args.job_trace:
            events.extend(job_trace_events(path))
    except InputError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if not events:
        print("No timestamped events found in the given inputs.", file=sys.stderr)
        return 1

    threshold = _LEVELS[args.min_level]
    selected = sorted(
        (event for event in events if _LEVELS.get(event.level, 20) >= threshold),
        key=lambda event: event.timestamp,
    )
    try:
        for line in render(selected, args.format):
            print(line)
    except BrokenPipeError:
        # Output piped into `head` and friends; stop quietly.
        sys.stderr.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
