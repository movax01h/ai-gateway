"""Command line for the model catalog.

Usage:
    python -m ai_gateway.catalog validate             # the catalog files shipped in this image
    python -m ai_gateway.catalog validate catalog.yml # a single-file catalog, e.g. in the catalog repository's CI
    python -m ai_gateway.catalog encode catalog.yml --version v12  # the value for storage 'env'
    python -m ai_gateway.catalog decode < value.txt   # the catalog in an encoded value, as YAML
    python -m ai_gateway.catalog combine > catalog.yml  # the shipped catalog files as one single-file catalog

``validate`` runs the same checks AI Gateway runs when it loads a catalog, using the code of this image; its file
can also hold an encoded value. ``encode`` runs them too and prints the value only when the catalog is valid.
``combine`` joins the shipped files as they are, comments and YAML anchors included, for the catalog repository.
Commands exit with 0 on success, 1 when the catalog is invalid or cannot be read, and 2 on a usage error.
"""

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

import yaml
from pydantic import ValidationError

from ai_gateway.catalog.provider import (
    CATALOG_VERSION_KEY,
    CatalogLoadError,
    CatalogProvider,
    SingleFileCatalogProvider,
    decode_catalog,
    encode_catalog,
)
from ai_gateway.model_selection.model_selection_config import (
    ModelSelectionConfig,
    shipped_catalog_paths,
    shipped_catalog_provider,
)


def validate_catalog(provider: CatalogProvider) -> list[str]:
    """Load the catalog from ``provider`` and run every model selection check on it.

    Env overrides such as ``AIGW_MODEL_SELECTION__DEFAULT_MODELS`` are not applied: this checks the catalog data
    alone.

    Returns:
        The problems found, empty when the catalog is valid.
    """
    config = ModelSelectionConfig(default_models_override={}, catalog_provider=provider)
    try:
        config.validate()
    except (CatalogLoadError, OSError) as exc:
        return [f"Could not load the catalog: {exc}"]
    except ValidationError as exc:
        return [
            f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
            for error in exc.errors()
        ]
    except (KeyError, TypeError) as exc:
        return _locate_entry_errors(provider) or [f"{type(exc).__name__}: {exc}"]
    except ValueError as exc:
        return str(exc).splitlines() or [type(exc).__name__]
    return []


# The key each list entry is indexed by, which the snapshot reads before any schema check.
_ENTRY_KEYS = {
    ("models", "models"): "gitlab_identifier",
    ("unit_primitives", "configurable_unit_primitives"): "feature_setting",
}


def _locate_entry_errors(provider: CatalogProvider) -> list[str]:
    """Name the entries that are not mappings or lack their identifying key.

    Building the snapshot fails on these with a bare ``KeyError`` or ``TypeError``, which does not say which
    entry is wrong.
    """
    documents = provider.load()
    errors = []
    for (document, section), key in _ENTRY_KEYS.items():
        entries = getattr(documents, document).get(section)
        if not isinstance(entries, list):
            errors.append(f"{section}: must be a list")
            continue
        for index, entry in enumerate(entries):
            if not isinstance(entry, dict):
                errors.append(f"{section}[{index}]: must be a mapping")
            elif key not in entry:
                errors.append(f"{section}[{index}]: missing required key '{key}'")
    return errors


def _print_errors(source: str, errors: list[str]) -> None:
    print(f"Catalog in {source} is invalid:", file=sys.stderr)
    for error in errors:
        print(f"  {error}", file=sys.stderr)


def _encode(catalog_file: Path, version: Optional[str]) -> int:
    errors = validate_catalog(SingleFileCatalogProvider(catalog_file))
    if errors:
        _print_errors(str(catalog_file), errors)
        return 1
    # validate_catalog has read and parsed the file already, so this cannot fail.
    document = decode_catalog(catalog_file.read_text(), catalog_file.name)
    if version is None:
        version = document.get(CATALOG_VERSION_KEY)
    document.pop(CATALOG_VERSION_KEY, None)
    print(encode_catalog(document, version))
    return 0


def _decode(value: str) -> int:
    try:
        document = decode_catalog(value, "the value")
    except CatalogLoadError as exc:
        print(f"Could not decode the catalog: {exc}", file=sys.stderr)
        return 1
    print(yaml.safe_dump(document, sort_keys=False, allow_unicode=True), end="")
    return 0


_COMBINED_HEADER = """\
# The model catalog: model definitions, the models each feature offers, and model restrictions.
#
# AI Gateway and the Duo Workflow Service read this file as one single-file catalog. Its top-level keys are those of
# models.yml, unit_primitives.yml and model_restrictions.yml in ai-assist, and every key keeps the schema it has
# there. Check a change with `python -m ai_gateway.catalog validate catalog.yml`. Do not add a `version` key: the
# activation job sets it to the release tag.
"""


def combine_shipped_files(paths: Sequence[Path]) -> str:
    """Join the shipped catalog files into one single-file catalog, keeping their comments and YAML anchors.

    Raises:
        CatalogLoadError: If the joined file does not parse to the same data as the files on their own, for
            example because two files define the same YAML anchor.
    """
    texts = [path.read_text() for path in paths]
    combined = _COMBINED_HEADER + "".join(
        f"\n# ---- From {path.name} ----\n\n{text.rstrip()}\n"
        for path, text in zip(paths, texts)
    )
    separate: dict = {}
    for path, text in zip(paths, texts):
        separate.update(decode_catalog(text, path.name) or {})
    if decode_catalog(combined, "the combined catalog") != separate:
        raise CatalogLoadError(
            "The combined catalog does not parse to the same data as the shipped files"
        )
    return combined


def _combine() -> int:
    try:
        print(combine_shipped_files(shipped_catalog_paths()), end="")
    except CatalogLoadError as exc:
        print(f"Could not combine the catalog files: {exc}", file=sys.stderr)
        return 1
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ai_gateway.catalog")
    commands = parser.add_subparsers(dest="command", required=True)
    validate = commands.add_parser(
        "validate", help="Check a model catalog against the code of this image."
    )
    validate.add_argument(
        "catalog_file",
        nargs="?",
        type=Path,
        help=(
            "A single-file catalog, as YAML or as an encoded value. Defaults to the catalog files shipped in "
            "this image."
        ),
    )
    encode = commands.add_parser(
        "encode",
        help="Validate a single-file catalog and print it as the value for storage 'env'.",
    )
    encode.add_argument("catalog_file", type=Path, help="A single-file catalog.")
    encode.add_argument(
        "--version",
        help="The version to store in the value, for example the release tag.",
    )
    decode = commands.add_parser(
        "decode", help="Print the catalog in an encoded value as YAML."
    )
    decode.add_argument(
        "value",
        nargs="?",
        help="The encoded value. Read from standard input when left out.",
    )
    commands.add_parser(
        "combine",
        help="Print the catalog files shipped in this image as one single-file catalog.",
    )
    args = parser.parse_args(argv)

    if args.command == "combine":
        return _combine()
    if args.command == "encode":
        return _encode(args.catalog_file, args.version)
    if args.command == "decode":
        return _decode(args.value if args.value is not None else sys.stdin.read())

    if args.catalog_file is not None:
        provider: CatalogProvider = SingleFileCatalogProvider(args.catalog_file)
        source = str(args.catalog_file)
    else:
        provider = shipped_catalog_provider()
        source = "the shipped catalog files"

    errors = validate_catalog(provider)
    if errors:
        _print_errors(source, errors)
        return 1

    print(f"Catalog in {source} is valid.")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
