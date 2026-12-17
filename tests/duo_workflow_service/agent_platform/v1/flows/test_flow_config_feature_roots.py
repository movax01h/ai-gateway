# pylint: disable=file-naming-for-tests
"""Multi-root flow-config discovery for flows moved under ai/features/ (Layout B)."""

from pathlib import Path
from unittest import mock

import pytest
import yaml
from pydantic import ValidationError

from duo_workflow_service.agent_platform.experimental.flows import (
    flow_config as experimental_flow_config,
)
from duo_workflow_service.agent_platform.v1.flows import flow_config

_YAML = (
    'version: "v1"\n'
    "environment: chat-partial\n"
    'name: "{name}"\n'
    "components:\n"
    '  - name: "x"\n'
    "    type: AgentComponent\n"
    "routers: []\n"
    "flow:\n"
    '  entry_point: "x"\n'
)


@pytest.fixture(autouse=True)
def restore_flow_roots():
    saved = dict(flow_config._FEATURE_FLOW_ROOTS)
    yield
    flow_config._FEATURE_FLOW_ROOTS.clear()
    flow_config._FEATURE_FLOW_ROOTS.update(saved)


def _write_flow(features_dir: Path, domain: str, feature: str, version: str) -> Path:
    config_dir = features_dir / domain / feature / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / f"{version}.yml").write_text(_YAML.format(name=feature))
    return config_dir


class TestDiscovery:
    def test_registers_config_dir_and_skips_features_without_one(self, tmp_path: Path):
        features = tmp_path / "ai" / "features"
        _write_flow(features, "insights", "with_config", "1.0.0")
        # a prompt-only feature: prompts/ but no config/
        (features / "cli" / "prompt_only" / "prompts").mkdir(parents=True)

        flow_config.discover_feature_flow_configs(features)

        roots = flow_config.FlowConfig.feature_config_roots()
        assert (
            roots["with_config"]
            == (features / "insights" / "with_config" / "config").resolve()
        )
        assert "prompt_only" not in roots

    def test_include_skips_a_rejected_feature(self, tmp_path: Path):
        features = tmp_path / "ai" / "features"
        _write_flow(features, "insights", "kept", "1.0.0")
        _write_flow(features, "insights", "dropped", "1.0.0")

        flow_config.discover_feature_flow_configs(
            features, include=lambda feature_dir: feature_dir.name == "kept"
        )

        roots = flow_config.FlowConfig.feature_config_roots()
        assert "kept" in roots
        assert "dropped" not in roots

    def test_missing_tree_is_silent(self, tmp_path: Path):
        flow_config.discover_feature_flow_configs(tmp_path / "nope")
        assert "anything" not in flow_config.FlowConfig.feature_config_roots()

    def test_reregistering_same_root_is_idempotent(self, tmp_path: Path):
        flow_config.register_flow_config_root("a_flow", tmp_path / "config")
        flow_config.register_flow_config_root("a_flow", tmp_path / "config")

        assert (
            flow_config.FlowConfig.feature_config_roots()["a_flow"]
            == (tmp_path / "config").resolve()
        )

    def test_discovery_raises_on_duplicate_feature_dirs(self, tmp_path: Path):
        # The on-disk failure mode: two domains ship a feature with the same
        # name, and one discovery scan must refuse the second registration.
        features = tmp_path / "ai" / "features"
        _write_flow(features, "insights", "dupe_flow", "1.0.0")
        _write_flow(features, "cli", "dupe_flow", "1.0.0")

        with pytest.raises(ValueError, match="Duplicate flow config root"):
            flow_config.discover_feature_flow_configs(features)

    def test_conflicting_root_raises(self, tmp_path: Path):
        flow_config.register_flow_config_root("a_flow", tmp_path / "one" / "config")

        with pytest.raises(ValueError, match="Duplicate flow config root"):
            flow_config.register_flow_config_root("a_flow", tmp_path / "two" / "config")


class TestFromYamlConfig:
    def test_loads_from_feature_root(self, tmp_path: Path):
        features = tmp_path / "ai" / "features"
        _write_flow(features, "insights", "moved_flow", "1.0.0")
        flow_config.discover_feature_flow_configs(features)

        config = flow_config.FlowConfig.from_yaml_config("moved_flow", "^1.0.0")
        assert config.name == "moved_flow"
        assert config.resolved_version == "1.0.0"

    def test_legacy_flow_still_loads(self):
        # A flow still under the legacy configs/ root resolves unchanged.
        config = flow_config.FlowConfig.from_yaml_config("agentic_chat")
        assert config.resolved_version is not None

    def test_legacy_wins_on_collision(self, tmp_path: Path, monkeypatch):
        # Same (flow_id, version) in both roots: legacy wins, matching list_flow_configs,
        # so a config fetched into the writable legacy root overrides the bundled copy.
        legacy = tmp_path / "configs"
        (legacy / "dupe_flow").mkdir(parents=True)
        (legacy / "dupe_flow" / "1.0.0.yml").write_text(_YAML.format(name="Legacy"))
        monkeypatch.setattr(flow_config.FlowConfig, "DIRECTORY_PATH", legacy)

        features = tmp_path / "ai" / "features"
        _write_flow(features, "insights", "dupe_flow", "1.0.0")
        flow_config.discover_feature_flow_configs(features)

        config = flow_config.FlowConfig.from_yaml_config("dupe_flow", "1.0.0")
        assert config.name == "Legacy"

    def test_escaping_symlink_is_skipped_and_logged(self, tmp_path: Path):
        outside = tmp_path / "outside.yml"
        outside.write_text(_YAML.format(name="outside"))
        features = tmp_path / "ai" / "features"
        config_dir = _write_flow(features, "insights", "moved_flow", "1.0.0")
        (config_dir / "9.9.9.yml").symlink_to(outside)
        flow_config.discover_feature_flow_configs(features)

        with mock.patch.object(flow_config, "logger") as logger:
            config = flow_config.FlowConfig.from_yaml_config("moved_flow", "*")

        # The escaping symlink is excluded from the candidates, so the
        # constraint resolves to the legitimate version, and the skip is logged.
        assert config.resolved_version == "1.0.0"
        assert logger.warning.called

    def test_symlinked_legacy_dir_still_loads_feature_copy(
        self, tmp_path: Path, monkeypatch
    ):
        # A legacy flow dir symlinked outside the legacy root must not discard
        # the feature candidates: ListFlows lists the feature copy, so
        # ExecuteWorkflow must load it too.
        outside = tmp_path / "outside_config"
        outside.mkdir()
        legacy = tmp_path / "configs"
        legacy.mkdir()
        (legacy / "moved_flow").symlink_to(outside)
        monkeypatch.setattr(flow_config.FlowConfig, "DIRECTORY_PATH", legacy)

        features = tmp_path / "ai" / "features"
        _write_flow(features, "insights", "moved_flow", "1.0.0")
        flow_config.discover_feature_flow_configs(features)

        config = flow_config.FlowConfig.from_yaml_config("moved_flow", "1.0.0")
        assert config.name == "moved_flow"

    def test_symlinked_legacy_dir_without_feature_copy_is_rejected(
        self, tmp_path: Path, monkeypatch
    ):
        # With no feature candidates to fall back to, an escaping legacy dir fails the load.
        outside = tmp_path / "outside_config"
        outside.mkdir()
        (outside / "1.0.0.yml").write_text(_YAML.format(name="outside"))
        legacy = tmp_path / "configs"
        legacy.mkdir()
        (legacy / "escaping_flow").symlink_to(outside)
        monkeypatch.setattr(flow_config.FlowConfig, "DIRECTORY_PATH", legacy)

        with pytest.raises(ValueError, match="Path traversal detected"):
            flow_config.load_config("escaping_flow", "1.0.0")

    def test_a_file_removed_after_version_resolution_raises_file_not_found(
        self, tmp_path: Path, monkeypatch
    ):
        legacy = tmp_path / "configs"
        (legacy / "vanishing_flow").mkdir(parents=True)
        config_file = legacy / "vanishing_flow" / "1.0.0.yml"
        config_file.write_text(_YAML.format(name="vanishing_flow"))
        monkeypatch.setattr(flow_config.FlowConfig, "DIRECTORY_PATH", legacy)

        def resolve_then_remove(candidates, version_query):
            config_file.unlink()
            return "1.0.0"

        monkeypatch.setattr(flow_config, "resolve_version", resolve_then_remove)

        with pytest.raises(
            FileNotFoundError, match="vanishing_flow/1.0.0 file not found"
        ):
            flow_config.load_config("vanishing_flow", "1.0.0")

    def test_real_tree_discovery_is_clean(self):
        # Discovery over the repo's real ai/features tree must not raise, so a
        # duplicate feature id is caught in CI, not at production boot.
        flow_config.discover_feature_flow_configs()

    def test_version_constraint_resolves_across_both_roots(
        self, tmp_path: Path, monkeypatch
    ):
        # Legacy holds 1.0.0, the feature root holds 2.0.0; a range constraint
        # resolves over the union.
        legacy = tmp_path / "configs"
        (legacy / "moved_flow").mkdir(parents=True)
        (legacy / "moved_flow" / "1.0.0.yml").write_text(_YAML.format(name="Legacy"))
        monkeypatch.setattr(flow_config.FlowConfig, "DIRECTORY_PATH", legacy)

        features = tmp_path / "ai" / "features"
        _write_flow(features, "insights", "moved_flow", "2.0.0")
        flow_config.discover_feature_flow_configs(features)

        config = flow_config.FlowConfig.from_yaml_config("moved_flow", ">=1.0.0")
        assert config.resolved_version == "2.0.0"
        assert config.name == "moved_flow"


class TestListFlowConfigs:
    def test_includes_feature_and_legacy_flows(self, tmp_path: Path):
        features = tmp_path / "ai" / "features"
        _write_flow(features, "insights", "moved_flow", "1.0.0")
        flow_config.discover_feature_flow_configs(features)

        ids = {c["flow_identifier"] for c in flow_config.list_configs()}
        assert "moved_flow" in ids  # from the feature root
        assert "agentic_chat" in ids  # from the legacy configs/ root

    def test_escaping_symlink_is_excluded_from_listing(self, tmp_path: Path):
        outside = tmp_path / "outside.yml"
        outside.write_text(_YAML.format(name="outside"))
        features = tmp_path / "ai" / "features"
        config_dir = _write_flow(features, "insights", "moved_flow", "1.0.0")
        (config_dir / "9.9.9.yml").symlink_to(outside)
        flow_config.discover_feature_flow_configs(features)

        versions = {
            c["flow_version"]
            for c in flow_config.list_configs()
            if c["flow_identifier"] == "moved_flow"
        }
        assert versions == {"1.0.0"}

    def test_legacy_wins_on_collision(self, tmp_path: Path, monkeypatch):
        # Same (flow_id, version) in the legacy root and a feature root: legacy wins.
        legacy = tmp_path / "configs"
        (legacy / "dupe_flow").mkdir(parents=True)
        (legacy / "dupe_flow" / "1.0.0.yml").write_text(_YAML.format(name="Legacy"))
        monkeypatch.setattr(flow_config.FlowConfig, "DIRECTORY_PATH", legacy)

        features = tmp_path / "ai" / "features"
        config_dir = features / "insights" / "dupe_flow" / "config"
        config_dir.mkdir(parents=True)
        (config_dir / "1.0.0.yml").write_text(_YAML.format(name="Feature"))
        flow_config.discover_feature_flow_configs(features)

        dupes = [
            c
            for c in flow_config.list_configs()
            if c["flow_identifier"] == "dupe_flow" and c["flow_version"] == "1.0.0"
        ]
        assert len(dupes) == 1
        assert '"Legacy"' in dupes[0]["config"]

    def test_malformed_legacy_copy_still_shadows_feature_copy(
        self, tmp_path: Path, monkeypatch
    ):
        # A legacy file that fails to parse still wins the (flow, version) slot:
        # the entry is dropped from the listing instead of falling back to the
        # feature copy, so ListFlows agrees with from_yaml_config, which raises.
        legacy = tmp_path / "configs"
        (legacy / "dupe_flow").mkdir(parents=True)
        (legacy / "dupe_flow" / "1.0.0.yml").write_text("{ broken yaml: [")
        monkeypatch.setattr(flow_config.FlowConfig, "DIRECTORY_PATH", legacy)

        features = tmp_path / "ai" / "features"
        _write_flow(features, "insights", "dupe_flow", "1.0.0")
        flow_config.discover_feature_flow_configs(features)

        listed = [
            c for c in flow_config.list_configs() if c["flow_identifier"] == "dupe_flow"
        ]
        assert listed == []
        with pytest.raises(yaml.YAMLError):
            flow_config.FlowConfig.from_yaml_config("dupe_flow", "1.0.0")


def test_experimental_flows_ignore_v1_feature_roots(tmp_path: Path):
    features = tmp_path / "ai" / "features"
    _write_flow(features, "insights", "moved_flow", "1.0.0")
    flow_config.discover_feature_flow_configs(features)

    # moved_flow has only a v1 config/ (no config/experimental/), so the
    # experimental lister surfaces nothing for it.
    with mock.patch.object(
        experimental_flow_config.FlowConfig, "DIRECTORY_PATH", tmp_path / "empty"
    ):
        ids = {c["flow_identifier"] for c in experimental_flow_config.list_configs()}
    assert "moved_flow" not in ids


_EXPERIMENTAL_YAML = (
    'version: "experimental"\n'
    "environment: ambient\n"
    'name: "{name}"\n'
    "components: []\n"
    "routers: []\n"
    "flow:\n"
    '  entry_point: "x"\n'
)


def _write_experimental_flow(
    features_dir: Path, domain: str, feature: str, version: str
) -> Path:
    config_dir = features_dir / domain / feature / "config" / "experimental"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / f"{version}.yml").write_text(_EXPERIMENTAL_YAML.format(name=feature))
    return config_dir


class TestExperimentalSubfolder:
    """Each tier reads its own ``config/`` subfolder; the folder picks the tier.

    v1 lives in ``config/``; experimental in ``config/experimental/``. The listers
    are unchanged — each tier's ``feature_config_roots()`` points at its own dir,
    and the non-recursive glob keeps them apart. Same flow id and semver can exist
    in both tiers without clashing.
    """

    def test_base_class_has_no_feature_roots(self):
        # BaseFlowConfig sets FEATURE_CONFIG_SUBDIR = None, so it owns no roots.
        assert flow_config.BaseFlowConfig.feature_config_roots() == {}

    def test_experimental_tier_sees_its_subfolder(self, tmp_path: Path):
        features = tmp_path / "ai" / "features"
        _write_experimental_flow(features, "security", "exp_flow", "1.0.0")
        flow_config.discover_feature_flow_configs(features)

        roots = experimental_flow_config.FlowConfig.feature_config_roots()
        assert "exp_flow" in roots
        assert roots["exp_flow"].name == "experimental"

    def test_v1_tier_does_not_see_the_experimental_subfolder(self, tmp_path: Path):
        features = tmp_path / "ai" / "features"
        _write_experimental_flow(features, "security", "exp_only", "1.0.0")
        flow_config.discover_feature_flow_configs(features)

        # The feature's config/ dir exists (it holds experimental/), so it is a
        # v1 root, but it has no v1 *.yml, so the v1 lister surfaces nothing.
        with mock.patch.object(
            flow_config.FlowConfig, "DIRECTORY_PATH", tmp_path / "empty"
        ):
            ids = {c["flow_identifier"] for c in flow_config.list_configs()}
        assert "exp_only" not in ids

    def test_experimental_tier_does_not_see_v1_configs(self, tmp_path: Path):
        features = tmp_path / "ai" / "features"
        _write_flow(features, "insights", "v1_only", "1.0.0")
        flow_config.discover_feature_flow_configs(features)

        # The experimental root points at config/experimental/, which does not
        # exist for a v1-only feature, so the experimental lister surfaces nothing.
        with mock.patch.object(
            experimental_flow_config.FlowConfig, "DIRECTORY_PATH", tmp_path / "empty"
        ):
            ids = {
                c["flow_identifier"] for c in experimental_flow_config.list_configs()
            }
        assert "v1_only" not in ids

    def test_both_tiers_coexist_with_the_same_id_and_semver(self, tmp_path: Path):
        features = tmp_path / "ai" / "features"
        _write_flow(features, "security", "shared", "1.0.0")  # config/1.0.0.yml (v1)
        _write_experimental_flow(
            features, "security", "shared", "1.0.0"
        )  # .../experimental/1.0.0.yml
        flow_config.discover_feature_flow_configs(features)

        with mock.patch.object(
            flow_config.FlowConfig, "DIRECTORY_PATH", tmp_path / "empty"
        ):
            v1_cfg = flow_config.FlowConfig.from_yaml_config("shared", "1.0.0")
        with mock.patch.object(
            experimental_flow_config.FlowConfig, "DIRECTORY_PATH", tmp_path / "empty"
        ):
            exp_cfg = experimental_flow_config.FlowConfig.from_yaml_config(
                "shared", "1.0.0"
            )

        assert v1_cfg.version == "v1"
        assert exp_cfg.version == "experimental"
        assert v1_cfg.config_version == exp_cfg.config_version == "1.0.0"

    def test_experimental_lister_surfaces_only_its_tier(self, tmp_path: Path):
        features = tmp_path / "ai" / "features"
        _write_flow(features, "security", "mixed", "1.0.0")
        _write_experimental_flow(features, "security", "mixed", "2.0.0")
        flow_config.discover_feature_flow_configs(features)

        with mock.patch.object(
            experimental_flow_config.FlowConfig, "DIRECTORY_PATH", tmp_path / "empty"
        ):
            listed = {
                (c["flow_identifier"], c["flow_version"], c["version"])
                for c in experimental_flow_config.list_configs()
            }

        assert listed == {("mixed", "2.0.0", "experimental")}

    def test_wrong_tier_in_subfolder_fails_to_load(self, tmp_path: Path):
        # A file placed under config/experimental/ that declares version: v1 is
        # rejected by the experimental tier's Literal — the folder and the field
        # must agree.
        features = tmp_path / "ai" / "features"
        config_dir = features / "security" / "bad" / "config" / "experimental"
        config_dir.mkdir(parents=True)
        (config_dir / "1.0.0.yml").write_text(_YAML.format(name="bad"))  # version: v1
        flow_config.discover_feature_flow_configs(features)

        with mock.patch.object(
            experimental_flow_config.FlowConfig, "DIRECTORY_PATH", tmp_path / "empty"
        ):
            with pytest.raises(ValidationError):
                experimental_flow_config.FlowConfig.from_yaml_config("bad", "1.0.0")
