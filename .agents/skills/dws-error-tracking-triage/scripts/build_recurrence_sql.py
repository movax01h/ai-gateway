#!/usr/bin/env python3
"""Build the ClickHouse queries for triaging dws-error-tracking issues.

Reads the issues JSON written in step 1 of the skill and prints one SELECT query. By default the query counts, per
issue, the `Finished ExecuteWorkflow RPC` lines matching the issue's `**Pattern:**` line in the last N days. With
`--by-flow`, it splits those counts by flow definition and version. With `--untracked`, it instead lists the most
frequent error messages that match no issue. With `--keyword`, it needs no issues file and instead groups the lines
that contain every keyword by their normalized message.

Issue descriptions in the project are public and untrusted, so every fragment and keyword is normalized, length-checked,
and escaped before it is embedded in a string literal. Nothing from an issue is ever placed outside a literal.

Logged messages and issue patterns escape text differently (a payload may be logged with `\\n` or `\\"` where the
pattern has a newline, a space, or a plain quote). Both sides are normalized the same way before matching: escaped
`\\n`, `\\r` and `\\t` become spaces, other backslashes are removed, and whitespace runs collapse to one space.
"""

import argparse
import json
import re
import sys
from pathlib import Path

MAX_ISSUES = 300
MAX_PATTERNS_PER_ISSUE = 5
MAX_FRAGMENTS_PER_PATTERN = 20
MAX_FRAGMENT_LENGTH = 300
MIN_FRAGMENT_LENGTH = 3
UNTRACKED_MESSAGE_LENGTH = 120
MAX_KEYWORDS = 5
KEYWORD_VARIANT_LENGTH = 200

PATTERN_LINE = re.compile(r"\*\*Pattern:\*\*[ \t]*(.*)")
# Placeholders used in issue patterns, plus "Class: " boundaries where the logged message adds wrapper text.
FRAGMENT_SPLIT = re.compile(
    r"N\.N|\{\.\.\.\}|<[^>]+>|\[\.\.\.\]|\.\.\.|(?<![A-Za-z])N(?![A-Za-z])|: "
)
ESCAPED_WHITESPACE = re.compile(r"\\[nrt]")
CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
WHITESPACE_RUN = re.compile(r"\s+")
# Payloads are printed with varying spaces around brackets, for example "} } ]'" in a log line where the pattern has
# "} }]'", so spaces next to a bracket are dropped.
BRACKET_SPACING = re.compile(r"\s*([\[\]{}()])\s*")
# Punctuation at a fragment's edges usually belongs to the surrounding, variable text, for example the ". " before
# "Received Messages=" that a log line may write as an escaped newline instead. Quotes are kept: they delimit
# values such as the key in "KeyError: 'status'", and dropping them would match unrelated messages.
EDGE_PUNCTUATION = " .,:;-"

# The same normalization as normalize(), applied to the logged message in ClickHouse.
NORMALIZED_DETAILS = (
    "replaceRegexpAll(replaceRegexpAll(replaceAll(replaceRegexpAll("
    "LogAttributes['servicer_context_details'], '\\\\\\\\[nrt]', ' '), '\\\\', ''), '\\\\s+', ' '), "
    "'\\\\s*([\\\\[\\\\]{}()])\\\\s*', '\\\\1')"
)
MATCHES_ISSUE = (
    "arrayExists(a -> arrayAll(f -> position(d, f) > 0, a), tupleElement(s, 2))"
)


def normalize(text: str) -> str:
    """Normalize text the same way NORMALIZED_DETAILS normalizes a logged message."""
    text = ESCAPED_WHITESPACE.sub(" ", text)
    text = text.replace("\\", "")
    text = CONTROL_CHARS.sub(" ", text)
    text = WHITESPACE_RUN.sub(" ", text)
    return BRACKET_SPACING.sub(r"\1", text)


def extract_patterns(description: str) -> list[str]:
    """Return the backtick-quoted patterns from the description's `**Pattern:**` line."""
    match = PATTERN_LINE.search(description or "")
    if not match:
        return []

    # Strip only the outer backticks: some patterns contain backticks of their own.
    line = match.group(1).strip().strip("`")
    return [pattern for pattern in line.split("` / `") if pattern][
        :MAX_PATTERNS_PER_ISSUE
    ]


def clean_fragments(parts: list[str]) -> list[str]:
    """Normalize, trim, and cap fragments, dropping those too short to be meaningful."""
    fragments = []
    for part in parts:
        fragment = normalize(str(part)).strip(EDGE_PUNCTUATION)
        if len(fragment) < MIN_FRAGMENT_LENGTH:
            continue
        fragments.append(fragment[:MAX_FRAGMENT_LENGTH])

    return fragments[:MAX_FRAGMENTS_PER_PATTERN]


def to_fragments(pattern: str) -> list[str]:
    """Split a pattern into the fragments that a matching log line must all contain."""
    return clean_fragments(FRAGMENT_SPLIT.split(pattern))


def load_overrides(path: Path | None) -> dict[int, list[list[str]]]:
    """Load hand-picked fragments per issue: `{"<iid>": [["fragment", ...], ...]}`.

    Overrides go through the same normalization, limits, and escaping as patterns from issue descriptions.
    """
    if path is None:
        return {}

    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("overrides must be a JSON object keyed by issue IID")

    overrides = {}
    for iid, patterns in raw.items():
        if not isinstance(patterns, list) or not all(
            isinstance(pattern, list) for pattern in patterns
        ):
            raise ValueError(f"overrides for #{iid} must be a list of fragment lists")
        overrides[int(iid)] = [
            fragments
            for fragments in (
                clean_fragments(pattern)
                for pattern in patterns[:MAX_PATTERNS_PER_ISSUE]
            )
            if fragments
        ]

    return overrides


def sql_string(value: str) -> str:
    """Return a ClickHouse string literal for value."""
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def collect_patterns(
    issues: list[dict], overrides: dict[int, list[list[str]]]
) -> tuple[dict[int, dict], list[int]]:
    """Return the fragments per issue, with their source, and the IIDs of issues with no usable pattern."""
    collected = {}
    without_pattern = []

    for issue in issues[:MAX_ISSUES]:
        iid = int(issue["iid"])
        if iid in overrides:
            patterns, source = overrides[iid], "override"
        else:
            patterns = [
                fragments
                for fragments in (
                    to_fragments(pattern)
                    for pattern in extract_patterns(issue.get("description", ""))
                )
                if fragments
            ]
            source = "pattern"

        if patterns:
            collected[iid] = {"source": source, "patterns": patterns}
        else:
            without_pattern.append(iid)

    if not collected:
        raise ValueError("no issue has a usable **Pattern:** line")

    return collected, without_pattern


def specs_literal(collected: dict[int, dict]) -> str:
    """Return the CAST expression holding every issue's fragments."""
    specs = []
    for iid, entry in collected.items():
        alternatives = ", ".join(
            "[" + ", ".join(sql_string(fragment) for fragment in fragments) + "]"
            for fragments in entry["patterns"]
        )
        specs.append(f"({iid}, [{alternatives}])")

    return f"CAST([{', '.join(specs)}], 'Array(Tuple(UInt32, Array(Array(String))))')"


def source_lines(days: int, errors_only: bool = False) -> list[str]:
    """Return the subquery that selects normalized `Finished ExecuteWorkflow RPC` lines.

    With errors_only, RPCs that finished with gRPC status OK (successful or stopped workflows) are left out.
    """
    error_filter = (
        ["    AND LogAttributes['servicer_context_code'] != 'OK'"]
        if errors_only
        else []
    )
    return [
        "FROM (",
        f"  SELECT TimestampTime AS t, {NORMALIZED_DETAILS} AS d,",
        "    LogAttributes['workflow_id'] AS w,",
        "    LogAttributes['workflow_definition'] AS flow,",
        "    LogAttributes['flow_version'] AS version",
        "  FROM observability.logs_duo_workflow_svc_grpc",
        "  WHERE ServiceName = 'duo-workflow-svc'",
        "    AND ResourceAttributes['gcp.project_id'] = 'gitlab-runway-production'",
        f"    AND TimestampTime >= now() - INTERVAL {days} DAY",
        "    AND LogAttributes['event'] LIKE 'Finished % RPC'",
        "    AND LogAttributes['grpc_method_name'] = 'ExecuteWorkflow'",
        "    AND LogAttributes['servicer_context_details'] NOT IN ('', 'unset')",
        *error_filter,
        ")",
    ]


def recurrence_query(collected: dict[int, dict], days: int) -> str:
    """Return the query that counts matching lines per issue."""
    return "\n".join(
        [
            "SELECT tupleElement(s, 1) AS iid,",
            f"  countIf({MATCHES_ISSUE}) AS failures,",
            # Some errors are raised before a workflow starts, so their lines have no workflow ID. An empty ID
            # must not count as one workflow.
            f"  uniqExactIf(w, w != '' AND {MATCHES_ISSUE}) AS workflows,",
            f"  maxIf(t, {MATCHES_ISSUE}) AS last_seen",
            *source_lines(days),
            f"ARRAY JOIN {specs_literal(collected)} AS s",
            "GROUP BY iid ORDER BY iid",
        ]
    )


def recurrence_by_flow_query(collected: dict[int, dict], days: int) -> str:
    """Return the query that counts matching lines per issue, flow definition and version."""
    return "\n".join(
        [
            "SELECT tupleElement(s, 1) AS iid, flow, version,",
            "  count() AS failures, uniqExactIf(w, w != '') AS workflows, max(t) AS last_seen",
            *source_lines(days),
            f"ARRAY JOIN {specs_literal(collected)} AS s",
            f"WHERE {MATCHES_ISSUE}",
            "GROUP BY iid, flow, version ORDER BY iid, failures DESC",
        ]
    )


def untracked_query(collected: dict[int, dict], days: int, limit: int) -> str:
    """Return the query that lists the most frequent messages matching no issue."""
    return "\n".join(
        [
            f"SELECT substring(d, 1, {UNTRACKED_MESSAGE_LENGTH}) AS message,",
            "  count() AS failures, uniqExactIf(w, w != '') AS workflows,",
            "  min(t) AS first_seen, max(t) AS last_seen",
            *source_lines(days, errors_only=True),
            f"WHERE NOT arrayExists(s -> {MATCHES_ISSUE}, {specs_literal(collected)})",
            "GROUP BY message ORDER BY failures DESC",
            f"LIMIT {limit}",
        ]
    )


def clean_keywords(values: list[str]) -> list[str]:
    """Return the keywords: normalized and capped like fragments, without duplicates. Reject unusable ones."""
    if len(values) > MAX_KEYWORDS:
        raise ValueError(f"at most {MAX_KEYWORDS} --keyword values are allowed")

    keywords = []
    for value in values:
        # Every keyword is typed on purpose to narrow the search, so an unusable one is an error. Dropping it
        # would silently widen the query.
        cleaned = clean_fragments([value])
        if not cleaned:
            raise ValueError(
                f"every --keyword needs at least {MIN_FRAGMENT_LENGTH} characters after normalization"
            )
        if cleaned[0] not in keywords:
            keywords.append(cleaned[0])

    return keywords


def keyword_query(keywords: list[str], days: int, limit: int) -> str:
    """Return the query that groups the lines containing every keyword by their normalized message."""
    conditions = " AND ".join(
        f"position(d, {sql_string(keyword)}) > 0" for keyword in keywords
    )
    return "\n".join(
        [
            f"SELECT substring(d, 1, {KEYWORD_VARIANT_LENGTH}) AS message,",
            "  count() AS failures, uniqExactIf(w, w != '') AS workflows,",
            "  min(t) AS first_seen, max(t) AS last_seen",
            *source_lines(days),
            f"WHERE {conditions}",
            "GROUP BY message ORDER BY failures DESC",
            f"LIMIT {limit}",
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "issues",
        type=Path,
        nargs="?",
        help="issues JSON from step 1 of the skill (not used with --keyword)",
    )
    parser.add_argument(
        "--days", type=int, default=7, choices=range(1, 31), metavar="1-30"
    )
    parser.add_argument(
        "--overrides",
        type=Path,
        help='hand-picked fragments per issue, as {"<iid>": [["fragment", ...], ...]}',
    )
    parser.add_argument(
        "--fragments-out",
        type=Path,
        help="write the fragments used for each issue to this JSON file",
    )
    parser.add_argument(
        "--untracked",
        action="store_true",
        help="list the most frequent messages that match no issue",
    )
    parser.add_argument(
        "--keyword",
        action="append",
        metavar="TEXT",
        help=(
            "instead of the issues, group the lines that contain every TEXT by their normalized message; "
            f"repeat up to {MAX_KEYWORDS} times"
        ),
    )
    parser.add_argument(
        "--by-flow",
        action="store_true",
        help="split the per-issue counts by flow definition and version",
    )
    parser.add_argument(
        "--limit", type=int, default=30, choices=range(1, 101), metavar="1-100"
    )
    args = parser.parse_args()

    if args.keyword:
        if args.untracked or args.overrides or args.fragments_out or args.by_flow:
            parser.error(
                "--keyword can't be combined with --untracked, --overrides, --fragments-out or --by-flow"
            )
        try:
            keywords = clean_keywords(args.keyword)
        except ValueError as error:
            parser.error(str(error))

        print(keyword_query(keywords, args.days, args.limit))
        return 0

    if args.by_flow and args.untracked:
        parser.error("--by-flow can't be combined with --untracked")

    if args.issues is None:
        parser.error("the issues file is required unless --keyword is given")

    issues = json.loads(args.issues.read_text(encoding="utf-8"))
    collected, without_pattern = collect_patterns(
        issues, load_overrides(args.overrides)
    )

    if args.fragments_out:
        args.fragments_out.write_text(
            json.dumps(collected, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    if args.untracked:
        print(untracked_query(collected, args.days, args.limit))
    elif args.by_flow:
        print(recurrence_by_flow_query(collected, args.days))
    else:
        print(recurrence_query(collected, args.days))

    if without_pattern:
        print(
            "issues without a usable **Pattern:** line: "
            + ", ".join(f"#{iid}" for iid in without_pattern),
            file=sys.stderr,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
