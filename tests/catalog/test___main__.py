import io
from datetime import date
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml

from ai_gateway.catalog import CatalogLoadError, decode_catalog, encode_catalog
from ai_gateway.catalog.__main__ import combine_shipped_files, main
from ai_gateway.model_selection.model_selection_config import (
    ModelSelectionConfig,
    shipped_catalog_paths,
    shipped_catalog_provider,
)


@pytest.fixture(name="shipped_catalog")
def shipped_catalog_fixture() -> dict[str, Any]:
    """The shipped catalog files merged into one single-file catalog document."""
    documents = shipped_catalog_provider().load()
    return {
        **documents.models,
        **documents.unit_primitives,
        **documents.model_restrictions,
    }


def _write(tmp_path: Path, document: Any) -> str:
    path = tmp_path / "catalog.yml"
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return str(path)


def test_validate_accepts_the_shipped_files(capsys):
    assert main(["validate"]) == 0
    assert "Catalog in the shipped catalog files is valid." in capsys.readouterr().out


def test_validate_accepts_the_shipped_files_as_one_catalog_file(
    tmp_path, shipped_catalog, capsys
):
    path = _write(tmp_path, shipped_catalog)

    assert main(["validate", path]) == 0
    assert f"Catalog in {path} is valid." in capsys.readouterr().out


def test_validate_reports_cross_checks(tmp_path, shipped_catalog, capsys):
    shipped_catalog["configurable_unit_primitives"][0]["default_models"] = [
        "no_such_model"
    ]
    path = _write(tmp_path, shipped_catalog)

    assert main(["validate", path]) == 1
    err = capsys.readouterr().err
    assert f"Catalog in {path} is invalid:" in err
    assert "no_such_model" in err


def test_validate_reports_schema_errors_with_their_location(
    tmp_path, shipped_catalog, capsys
):
    shipped_catalog["models"][0]["max_context_tokens"] = "lots"
    path = _write(tmp_path, shipped_catalog)

    assert main(["validate", path]) == 1
    assert "max_context_tokens" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ({"models": []}, "missing keys"),
        ("not a mapping", "must be a mapping"),
    ],
)
def test_validate_reports_a_catalog_with_the_wrong_shape(
    tmp_path, capsys, document, message
):
    assert main(["validate", _write(tmp_path, document)]) == 1
    assert message in capsys.readouterr().err


@pytest.mark.parametrize(
    ("section", "entry", "message"),
    [
        (
            "models",
            "drop:gitlab_identifier",
            "models[0]: missing required key 'gitlab_identifier'",
        ),
        ("models", "not a mapping", "models[0]: must be a mapping"),
        (
            "configurable_unit_primitives",
            "drop:feature_setting",
            "configurable_unit_primitives[0]: missing required key 'feature_setting'",
        ),
        (
            "configurable_unit_primitives",
            "not a mapping",
            "configurable_unit_primitives[0]: must be a mapping",
        ),
    ],
)
def test_validate_names_the_entry_with_a_missing_key(
    tmp_path, shipped_catalog, capsys, section, entry, message
):
    if entry.startswith("drop:"):
        del shipped_catalog[section][0][entry.removeprefix("drop:")]
    else:
        shipped_catalog[section][0] = entry

    assert main(["validate", _write(tmp_path, shipped_catalog)]) == 1
    assert f"  {message}\n" in capsys.readouterr().err


def test_validate_reports_a_section_that_is_not_a_list(
    tmp_path, shipped_catalog, capsys
):
    shipped_catalog["models"] = {"gitlab_identifier": "model-1"}

    assert main(["validate", _write(tmp_path, shipped_catalog)]) == 1
    assert "models: must be a list" in capsys.readouterr().err


def test_validate_falls_back_to_the_exception(tmp_path, shipped_catalog, capsys):
    path = _write(tmp_path, shipped_catalog)

    with patch.object(
        ModelSelectionConfig, "validate", side_effect=KeyError("something_else")
    ) as validate:
        assert main(["validate", path]) == 1

    validate.assert_called_once_with()
    assert "KeyError: 'something_else'" in capsys.readouterr().err


def test_validate_reports_a_missing_file(tmp_path, capsys):
    assert main(["validate", str(tmp_path / "missing.yml")]) == 1
    assert "Could not load the catalog" in capsys.readouterr().err


def test_validate_accepts_an_encoded_value(tmp_path, shipped_catalog, capsys):
    path = tmp_path / "value.txt"
    path.write_text(encode_catalog(shipped_catalog, "v1"))

    assert main(["validate", str(path)]) == 0
    assert "is valid." in capsys.readouterr().out


class TestEncode:
    def test_prints_the_value_with_the_version(self, tmp_path, shipped_catalog, capsys):
        assert (
            main(["encode", _write(tmp_path, shipped_catalog), "--version", "v7"]) == 0
        )

        value = capsys.readouterr().out.strip()
        assert decode_catalog(value, "value") == {"version": "v7", **shipped_catalog}

    def test_keeps_the_version_of_the_file_unless_one_is_given(
        self, tmp_path, shipped_catalog, capsys
    ):
        path = _write(tmp_path, {"version": "v1", **shipped_catalog})

        assert main(["encode", path]) == 0
        assert decode_catalog(capsys.readouterr().out, "value")["version"] == "v1"

        assert main(["encode", path, "--version", "v2"]) == 0
        assert decode_catalog(capsys.readouterr().out, "value")["version"] == "v2"

    def test_without_a_version_stores_none(self, tmp_path, shipped_catalog, capsys):
        assert main(["encode", _write(tmp_path, shipped_catalog)]) == 0
        assert "version" not in decode_catalog(capsys.readouterr().out, "value")

    def test_accepts_an_unquoted_date(self, tmp_path, shipped_catalog, capsys):
        models = shipped_catalog["models"]
        index = next(i for i, model in enumerate(models) if "deprecation" in model)
        # safe_dump writes a date unquoted, so the file reads it back as a date.
        models[index]["deprecation"]["deprecation_date"] = date(2026, 11, 23)

        assert main(["encode", _write(tmp_path, shipped_catalog)]) == 0

        decoded = decode_catalog(capsys.readouterr().out, "value")
        assert decoded["models"][index]["deprecation"]["deprecation_date"] == (
            "2026-11-23"
        )

    def test_refuses_an_invalid_catalog(self, tmp_path, shipped_catalog, capsys):
        shipped_catalog["configurable_unit_primitives"][0]["default_models"] = [
            "no_such_model"
        ]

        assert main(["encode", _write(tmp_path, shipped_catalog)]) == 1
        captured = capsys.readouterr()
        assert captured.out == ""
        assert "no_such_model" in captured.err


class TestDecode:
    def test_prints_the_catalog_as_yaml(self, capsys):
        catalog = {"version": "v1", "models": [{"gitlab_identifier": "m"}]}

        assert main(["decode", encode_catalog(catalog)]) == 0
        assert yaml.safe_load(capsys.readouterr().out) == catalog

    def test_reads_standard_input(self, monkeypatch, capsys):
        monkeypatch.setattr("sys.stdin", io.StringIO(encode_catalog({"models": []})))

        assert main(["decode"]) == 0
        assert yaml.safe_load(capsys.readouterr().out) == {"models": []}

    def test_reports_a_broken_value(self, capsys):
        assert main(["decode", "H4sI-broken"]) == 1
        assert "Could not decode the catalog" in capsys.readouterr().err


class TestCombine:
    def test_the_combined_catalog_matches_the_shipped_files(
        self, shipped_catalog, capsys
    ):
        assert main(["combine"]) == 0

        combined = capsys.readouterr().out
        assert decode_catalog(combined, "combined") == shipped_catalog
        assert combined.startswith("# The model catalog")
        for path in shipped_catalog_paths():
            assert f"# ---- From {path.name} ----" in combined

    def test_rejects_files_that_do_not_combine(self, tmp_path):
        paths = [tmp_path / name for name in ("a.yml", "b.yml", "c.yml")]
        # A block scalar that keeps its trailing line breaks gets the blank line before the next file's heading.
        paths[0].write_text("models: []\nnote: |+\n  kept\n")
        paths[1].write_text("configurable_unit_primitives: []\n")
        paths[2].write_text("restricted_models: []\n")

        with pytest.raises(CatalogLoadError, match="does not parse to the same data"):
            combine_shipped_files(paths)

    def test_reports_files_that_do_not_combine(self, capsys):
        with patch(
            "ai_gateway.catalog.__main__.combine_shipped_files",
            side_effect=CatalogLoadError("boom"),
        ):
            assert main(["combine"]) == 1

        assert "Could not combine the catalog files: boom" in capsys.readouterr().err


def test_requires_a_command():
    with pytest.raises(SystemExit) as exc_info:
        main([])

    assert exc_info.value.code == 2
