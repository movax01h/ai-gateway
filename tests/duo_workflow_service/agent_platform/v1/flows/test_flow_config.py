# pylint: disable=too-many-lines
import json
from pathlib import Path
from typing import Annotated, Literal, get_args
from unittest.mock import patch

import pytest
import yaml
from langgraph.graph import StateGraph
from pydantic import ValidationError

from duo_workflow_service.agent_platform.experimental.flows.flow_config import (
    config_from_data as experimental_config_from_data,
)
from duo_workflow_service.agent_platform.v1.components import (
    BaseComponent,
    RouterProtocol,
)
from duo_workflow_service.agent_platform.v1.flows import flow_config
from duo_workflow_service.agent_platform.v1.flows.flow_config import (
    CONFIG_CLASSES,
    FlowConfig,
    FlowConfigMetadata,
    PartialFlowConfig,
    _safe_resolve,
    config_from_data,
    discover_feature_flow_configs,
    list_configs,
    load_component_class,
    load_config,
    resolve_registry_file,
)
from duo_workflow_service.agent_platform.v1.routers.base import BaseRouter
from lib.feature_roots import default_features_dir


@pytest.fixture(name="feature_flow_roots")
def feature_flow_roots_fixture():
    with patch.dict(flow_config._FEATURE_FLOW_ROOTS):
        discover_feature_flow_configs()
        yield


class TestFlowConfig:
    """Test FlowConfig class functionality."""

    def test_input_json_schemas_by_category_with_no_inputs(self):
        """Test input_json_schemas_by_category returns empty dict when no inputs defined."""
        config_data = {
            "flow": {"entry_point": "agent"},
            "components": [{"name": "agent", "type": "AgentComponent"}],
            "routers": [{"from": "agent", "to": "end"}],
            "environment": "ambient",
            "version": "v1",
        }

        config = FlowConfig(**config_data)
        result = config.input_json_schemas_by_category()

        assert not result

    def test_input_json_schemas_by_category_with_inputs_none(self):
        """Test input_json_schemas_by_category returns empty dict when inputs is None."""
        config_data = {
            "flow": {"entry_point": "agent", "inputs": None},
            "components": [{"name": "agent", "type": "AgentComponent"}],
            "routers": [{"from": "agent", "to": "end"}],
            "environment": "ambient",
            "version": "v1",
        }

        config = FlowConfig(**config_data)
        result = config.input_json_schemas_by_category()

        assert not result

    def test_input_json_schemas_by_category_single_category_single_field(self):
        """Test input_json_schemas_by_category with single category and single field."""
        config_data = {
            "flow": {
                "entry_point": "agent",
                "inputs": [
                    {
                        "category": "user_input",
                        "input_schema": {
                            "message": {"type": "string", "description": "User message"}
                        },
                    }
                ],
            },
            "components": [{"name": "agent", "type": "AgentComponent"}],
            "routers": [{"from": "agent", "to": "end"}],
            "environment": "ambient",
            "version": "v1",
        }

        config = FlowConfig(**config_data)
        result = config.input_json_schemas_by_category()

        expected = {
            "user_input": {
                "$schema": "https://json-schema.org/draft/2020-12/schema#",
                "additionalProperties": True,
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "User message"}
                },
                "required": ["message"],
            }
        }

        assert result == expected

    def test_input_json_schemas_by_category_multiple_categories_multiple_fields(self):
        """Test input_json_schemas_by_category with multiple categories."""
        config_data = {
            "flow": {
                "entry_point": "agent",
                "inputs": [
                    {
                        "category": "user_input",
                        "input_schema": {
                            "message": {"type": "string", "description": "User message"}
                        },
                    },
                    {
                        "category": "system_config",
                        "input_schema": {
                            "timeout": {
                                "type": "number",
                                "format": "float",
                                "description": "Request timeout in seconds",
                            },
                            "debug_mode": {
                                "type": "boolean",
                                "description": "Enable debug logging",
                            },
                        },
                    },
                ],
            },
            "components": [{"name": "agent", "type": "AgentComponent"}],
            "routers": [{"from": "agent", "to": "end"}],
            "environment": "ambient",
            "version": "v1",
        }

        config = FlowConfig(**config_data)
        result = config.input_json_schemas_by_category()

        expected = {
            "user_input": {
                "$schema": "https://json-schema.org/draft/2020-12/schema#",
                "additionalProperties": True,
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "User message"}
                },
                "required": ["message"],
            },
            "system_config": {
                "$schema": "https://json-schema.org/draft/2020-12/schema#",
                "additionalProperties": True,
                "type": "object",
                "properties": {
                    "timeout": {
                        "type": "number",
                        "format": "float",
                        "description": "Request timeout in seconds",
                    },
                    "debug_mode": {
                        "type": "boolean",
                        "description": "Enable debug logging",
                    },
                },
                "required": ["timeout", "debug_mode"],
            },
        }

        assert result == expected

    def test_input_json_schemas_by_category_excludes_none_values(self):
        """Test that None values are excluded from the schema properties."""
        config_data = {
            "flow": {
                "entry_point": "agent",
                "inputs": [
                    {
                        "category": "user_input",
                        "input_schema": {
                            "message": {
                                "type": "string",
                                "description": "User message",
                                "format": None,  # This should be excluded
                            },
                            "optional_field": {
                                "type": "string"
                                # description and format are None by default, should be excluded
                            },
                        },
                    }
                ],
            },
            "components": [{"name": "agent", "type": "AgentComponent"}],
            "routers": [{"from": "agent", "to": "end"}],
            "environment": "ambient",
            "version": "v1",
        }

        config = FlowConfig(**config_data)
        result = config.input_json_schemas_by_category()

        expected = {
            "user_input": {
                "$schema": "https://json-schema.org/draft/2020-12/schema#",
                "additionalProperties": True,
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "User message"},
                    "optional_field": {"type": "string"},
                },
                "required": ["message", "optional_field"],
            }
        }

        assert result == expected

    def test_input_json_schemas_by_category_empty_input_list(self):
        """Test input_json_schemas_by_category with empty inputs list."""
        config_data = {
            "flow": {"entry_point": "agent", "inputs": []},
            "components": [{"name": "agent", "type": "AgentComponent"}],
            "routers": [{"from": "agent", "to": "end"}],
            "environment": "ambient",
            "version": "v1",
        }

        config = FlowConfig(**config_data)
        result = config.input_json_schemas_by_category()

        assert not result

    def test_flowconfig_creation_valid_data(self):
        """Test creating FlowConfig with valid data."""
        config_data = {
            "flow": {"entry_point": "agent"},
            "components": [
                {
                    "name": "agent",
                    "type": "AgentComponent",
                    "inputs": ["context:goal"],
                }
            ],
            "routers": [{"from": "agent", "to": "end"}],
            "environment": "ambient",
            "version": "v1",
        }

        config = FlowConfig(**config_data)

        assert config.flow.entry_point == "agent"
        assert len(config.components) == 1
        assert config.components[0]["name"] == "agent"
        assert len(config.routers) == 1
        assert config.environment == "ambient"
        assert config.version == "v1"

    def test_flowconfig_creation_missing_required_fields(self):
        """Test FlowConfig creation fails with missing required fields."""
        incomplete_data = {
            "flow": {"entry_point": "agent"},
            "components": [],
            # Missing routers, environment, version
        }

        with pytest.raises(ValidationError):
            FlowConfig(**incomplete_data)

    def test_flowconfig_from_yaml_config_success(self, tmp_path):
        """Test loading YAML config from file successfully."""
        config_data = {
            "flow": {"entry_point": "test_agent"},
            "components": [
                {
                    "name": "test_agent",
                    "type": "AgentComponent",
                    "inputs": ["context:goal"],
                }
            ],
            "routers": [{"from": "test_agent", "to": "end"}],
            "environment": "chat",
            "version": "v1",
        }

        config_file = tmp_path / "config" / "1.0.0.yml"
        config_file.parent.mkdir()

        with open(config_file, "w") as f:
            yaml.dump(config_data, f)

        with patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)):
            config = FlowConfig.from_yaml_config("config")

        assert config.flow.entry_point == "test_agent"
        assert config.environment == "chat"
        assert config.version == "v1"
        assert config.resolved_version == "1.0.0"

    @staticmethod
    def _write_config(tmp_path, flow_id, config_data):
        config_file = tmp_path / flow_id / "1.0.0.yml"
        config_file.parent.mkdir()
        config_file.write_text(yaml.dump(config_data))

    def test_a_chat_partial_file_without_routers_loads_as_partial_config(
        self, tmp_path
    ):
        self._write_config(
            tmp_path,
            "assistant",
            {
                "version": "v1",
                "environment": "chat-partial",
                "components": [
                    {"name": "chat_agent", "type": "AgentComponent", "toolset": []}
                ],
            },
        )

        with patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)):
            config = load_config("assistant")

        assert type(config) is PartialFlowConfig
        assert config.routers is None
        assert config.flow is None
        assert config.resolved_version == "1.0.0"
        assert config.config_id == "assistant"
        assert config.config_version == "1.0.0"

        completed = config.to_config()
        assert type(completed) is FlowConfig
        assert completed.routers == [{"from": "chat_agent", "to": "end"}]
        assert completed.flow.entry_point == "chat_agent"
        assert completed.config_id == "assistant"
        assert completed.config_version == "1.0.0"

    @pytest.mark.parametrize("environment", ["chat", "ambient"])
    def test_a_full_environment_file_still_loads_as_flow_config(
        self, tmp_path, environment
    ):
        config_data = {
            "version": "v1",
            "environment": environment,
            "components": [{"name": "agent", "type": "AgentComponent"}],
            "routers": [{"from": "agent", "to": "end"}],
            "flow": {"entry_point": "agent"},
        }
        self._write_config(tmp_path, "full", config_data)

        with patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)):
            config = load_config("full")

        assert type(config) is FlowConfig
        assert config.to_config() is config

    def test_from_yaml_config_loads_as_its_own_class(self, tmp_path):
        """Unlike ``load_config``, it doesn't pick a class from ``environment``."""
        self._write_config(
            tmp_path,
            "declared",
            {
                "version": "v1",
                "environment": "chat-partial",
                "components": [{"name": "agent", "type": "AgentComponent"}],
                "routers": [{"from": "agent", "to": "end"}],
                "flow": {"entry_point": "agent"},
            },
        )

        with patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)):
            config = FlowConfig.from_yaml_config("declared")

        assert type(config) is FlowConfig
        assert config.config_id == "declared"
        assert config.config_version == "1.0.0"

    def test_every_listed_class_claims_v1_environments_matching_its_own(self):
        """A listed class must claim v1 environments, exactly the ones its ``environment`` field takes."""
        environments = set(get_args(FlowConfig.model_fields["environment"].annotation))

        for config_cls in CONFIG_CLASSES:
            assert issubclass(config_cls, FlowConfig)
            assert config_cls.SUPPORTED_ENVIRONMENTS <= environments
            assert set(
                get_args(config_cls.model_fields["environment"].annotation)
            ) == set(config_cls.SUPPORTED_ENVIRONMENTS)

    def test_partial_config_relaxes_only_what_chat_partial_lets_authors_omit(self):
        """The mixin must not loosen ``FlowConfig``'s other fields (``version``, ``prompts``, …).

        ``flow`` and ``routers`` become optional. ``environment`` stays required and narrows to ``chat-partial``.
        """
        relaxed = {"flow", "routers", "environment"}
        full = FlowConfig.model_fields
        partial = PartialFlowConfig.model_fields

        assert partial.keys() == full.keys()
        assert {
            name: (field.annotation, field.is_required())
            for name, field in partial.items()
            if name not in relaxed
        } == {
            name: (field.annotation, field.is_required())
            for name, field in full.items()
            if name not in relaxed
        }
        assert not partial["flow"].is_required()
        assert not partial["routers"].is_required()
        assert partial["environment"].is_required()
        assert get_args(partial["environment"].annotation) == ("chat-partial",)

    def test_completing_without_entry_point_needs_a_named_component(self):
        """Validation accepts such a config, as before; only completing it needs the name."""
        config = config_from_data(
            {
                "version": "v1",
                "environment": "chat-partial",
                "components": [{"type": "AgentComponent"}],
            }
        )

        with pytest.raises(ValueError, match="needs a first component with a 'name'"):
            config.to_config()

    def test_a_chat_partial_config_with_entry_point_needs_no_component_name(self):
        config = config_from_data(
            {
                "version": "v1",
                "environment": "chat-partial",
                "components": [{"type": "AgentComponent"}],
                "flow": {"entry_point": "agent"},
            }
        )

        assert config.to_config().routers == [{"from": "agent", "to": "end"}]

    def test_an_environment_class_rejects_another_environment(self):
        with pytest.raises(ValidationError, match="environment"):
            PartialFlowConfig(
                **{
                    "version": "v1",
                    "environment": "chat",
                    "components": [{"name": "agent", "type": "AgentComponent"}],
                    "routers": [{"from": "agent", "to": "end"}],
                    "flow": {"entry_point": "agent"},
                }
            )

    @pytest.mark.parametrize("environment", ["chat", "ambient"])
    def test_a_full_environment_file_still_requires_routers(
        self, tmp_path, environment
    ):
        config_data = {
            "version": "v1",
            "environment": environment,
            "components": [{"name": "agent", "type": "AgentComponent"}],
            "flow": {"entry_point": "agent"},
        }
        self._write_config(tmp_path, "no_routers", config_data)

        with patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)):
            with pytest.raises(ValidationError, match="routers"):
                load_config("no_routers")

    @pytest.mark.parametrize(
        ("config_id", "version"),
        [("duo_permissions_assistant", "2.0.0"), ("flow_creator", "1.0.0")],
    )
    def test_a_shipped_chat_partial_file_keeps_its_declared_fields(
        self, config_id, version, feature_flow_roots
    ):
        config = load_config(config_id, version)
        path, _ = resolve_registry_file(FlowConfig, config_id, version)
        declared = yaml.safe_load(path.read_text())

        assert type(config) is PartialFlowConfig
        assert config.routers == declared["routers"]
        assert config.flow == FlowConfigMetadata(**declared["flow"])

    def test_flowconfig_from_yaml_config_file_not_found(self):
        """Test loading YAML config raises ValueError for missing flow."""
        with pytest.raises(ValueError, match="No version matching"):
            FlowConfig.from_yaml_config("nonexistent")

    def test_flowconfig_from_yaml_config_invalid_yaml(self, tmp_path):
        """Test loading invalid YAML raises YAMLError."""
        config_file = tmp_path / "invalid_config" / "1.0.0.yml"
        config_file.parent.mkdir()

        with open(config_file, "w") as f:
            f.write("invalid: yaml: content: [unclosed")

        with patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)):
            with pytest.raises(yaml.YAMLError) as exc_info:
                FlowConfig.from_yaml_config("invalid_config")

        assert "Error parsing YAML file" in str(exc_info.value)

    def test_a_registry_file_that_disappeared_names_the_flow(self, tmp_path):
        # A file deleted between version resolution and loading.
        with pytest.raises(FileNotFoundError, match="my_flow/1.0.0 file not found"):
            FlowConfig.from_registry_file(tmp_path / "1.0.0.yml", "my_flow", "1.0.0")

    @pytest.mark.parametrize(
        "malicious_path",
        [
            "config/../../etc/passwd",
            "/etc/config/absolute",
        ],
    )
    def test_flowconfig_from_yaml_config_path_traversal_protection(
        self, tmp_path, malicious_path
    ):
        """Test that path traversal attempts are blocked."""
        with patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)):
            with pytest.raises(ValueError, match="is not a bare name"):
                FlowConfig.from_yaml_config(malicious_path)

    @pytest.mark.parametrize(
        "obfuscated_path",
        [
            "%2e%2e/etc/passwd",  # URL-encoded ../
            "..%2fetc%2fpasswd",  # URL-encoded /
        ],
    )
    def test_flowconfig_from_yaml_config_obfuscated_paths_cannot_load(
        self, tmp_path, obfuscated_path
    ):
        """Test that obfuscated path traversal attempts cannot load config data."""
        with patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)):
            with pytest.raises((ValueError, FileNotFoundError)):
                FlowConfig.from_yaml_config(obfuscated_path)

    def test_flowconfig_from_yaml_config_symlink_outside_base_rejected(self, tmp_path):
        """Test that a symlink pointing outside the base directory is rejected."""
        base_dir = tmp_path / "configs"
        base_dir.mkdir()
        config_dir = base_dir / "my_flow"
        config_dir.mkdir()
        # real_file is outside base_dir — this must be rejected
        real_file = tmp_path / "secret.yml"
        real_file.write_text("secret: content")
        symlink_yml = config_dir / "1.0.0.yml"
        symlink_yml.symlink_to(real_file)

        with patch.object(FlowConfig, "DIRECTORY_PATH", base_dir):
            with pytest.raises(ValueError, match="No version matching"):
                FlowConfig.from_yaml_config("my_flow")

    def test_flowconfig_from_yaml_config_circular_symlink_raises_value_error(
        self, tmp_path
    ):
        """Test that a circular symlink raises ValueError, not OSError.

        Path.resolve() raises OSError (errno 40: Too many levels of symbolic links) for circular symlinks.
        _safe_resolve() must convert this to ValueError so callers see a consistent exception type and the error does
        not propagate as an unhandled 500 to the API layer.
        """
        base_dir = tmp_path / "configs"
        base_dir.mkdir()
        config_dir = base_dir / "my_flow"
        config_dir.mkdir()
        # Create a circular symlink: a.yml -> b.yml -> a.yml
        symlink_a = config_dir / "a.yml"
        symlink_b = config_dir / "b.yml"
        symlink_a.symlink_to(symlink_b)
        symlink_b.symlink_to(symlink_a)

        with pytest.raises(ValueError, match="Symlink resolution failed"):
            _safe_resolve(symlink_a, base_dir)

    def test_flowconfig_from_yaml_config_circular_symlink_in_flow_dir_skipped(
        self, tmp_path
    ):
        """Test that from_yaml_config skips circular symlinks when building available list.

        A circular symlink within base_path must not cause an unhandled OSError; it should be silently excluded from the
        available versions list.
        """
        config_data = {
            "flow": {"entry_point": "test_agent"},
            "components": [
                {
                    "name": "test_agent",
                    "type": "AgentComponent",
                    "inputs": ["context:goal"],
                }
            ],
            "routers": [{"from": "test_agent", "to": "end"}],
            "environment": "chat",
            "version": "v1",
        }
        base_dir = tmp_path / "configs"
        base_dir.mkdir()
        config_dir = base_dir / "my_flow"
        config_dir.mkdir()

        # Create a valid config file
        valid_file = config_dir / "1.0.0.yml"
        valid_file.write_text(yaml.dump(config_data))

        # Create a circular symlink alongside the valid file
        symlink_a = config_dir / "circular_a.yml"
        symlink_b = config_dir / "circular_b.yml"
        symlink_a.symlink_to(symlink_b)
        symlink_b.symlink_to(symlink_a)

        with patch.object(FlowConfig, "DIRECTORY_PATH", base_dir):
            # Should succeed, loading the valid 1.0.0.yml and ignoring the circular symlinks
            config = FlowConfig.from_yaml_config("my_flow")
            assert config.flow.entry_point == "test_agent"

    def test_flowconfig_from_yaml_config_symlink_within_base_allowed(self, tmp_path):
        """Test that a symlink pointing within the base directory is allowed."""
        config_data = {
            "flow": {"entry_point": "test_agent"},
            "components": [
                {
                    "name": "test_agent",
                    "type": "AgentComponent",
                    "inputs": ["context:goal"],
                }
            ],
            "routers": [{"from": "test_agent", "to": "end"}],
            "environment": "chat-partial",
            "version": "v1",
        }
        # Create the canonical config file
        canonical_dir = tmp_path / "canonical_flow"
        canonical_dir.mkdir()
        canonical_file = canonical_dir / "2.0.0.yml"
        with open(canonical_file, "w") as f:
            yaml.dump(config_data, f)

        # Create a symlink from another flow dir pointing to the canonical file
        alias_dir = tmp_path / "alias_flow"
        alias_dir.mkdir()
        symlink_yml = alias_dir / "1.0.0.yml"
        symlink_yml.symlink_to(canonical_file)

        with patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)):
            config = FlowConfig.from_yaml_config("alias_flow")
            assert config.flow.entry_point == "test_agent"

    @pytest.mark.parametrize(
        "safe_path",
        [
            "valid_config",
            "config_name",
            "test-config",
            "config_123",
        ],
    )
    def test_flowconfig_from_yaml_config_safe_paths_allowed(self, tmp_path, safe_path):
        """Test that legitimate flow names are allowed through security checks."""
        config_data = {
            "flow": {"entry_point": "test_agent"},
            "components": [
                {
                    "name": "test_agent",
                    "type": "AgentComponent",
                    "inputs": ["context:goal"],
                }
            ],
            "routers": [{"from": "test_agent", "to": "end"}],
            "environment": "chat-partial",
            "version": "v1",
        }

        config_path = tmp_path / safe_path / "1.0.0.yml"
        config_path.parent.mkdir(parents=True, exist_ok=True)

        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        with patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)):
            config = FlowConfig.from_yaml_config(safe_path)
            assert config.flow.entry_point == "test_agent"


_INLINE_PROMPT = {
    "prompt_id": "agent_prompt",
    "name": "agent prompt",
    "unit_primitives": [],
    "prompt_template": {"system": "You answer questions."},
}


@pytest.mark.parametrize(
    "build,version",
    [(config_from_data, "v1"), (experimental_config_from_data, "experimental")],
    ids=["v1", "experimental"],
)
class TestChatPartialRules:
    """What a chat-partial config may contain, refused when it is validated, in both schemas."""

    @pytest.mark.parametrize(
        "content,message",
        [
            (
                {"components": []},
                "Chat-partial environment allows exactly one component, but received 0",
            ),
            (
                {
                    "components": [
                        {"name": "one", "type": "AgentComponent"},
                        {"name": "two", "type": "AgentComponent"},
                    ]
                },
                "Chat-partial environment allows exactly one component, but received 2",
            ),
            (
                {"components": [{"name": "agent", "type": "OneOffComponent"}]},
                "Invalid component type: OneOffComponent",
            ),
            (
                {"components": [{"name": "agent"}]},
                "Invalid component type: None",
            ),
            (
                {
                    "components": [{"name": "agent", "type": "AgentComponent"}],
                    "prompts": [
                        _INLINE_PROMPT,
                        {**_INLINE_PROMPT, "prompt_id": "other_prompt"},
                    ],
                },
                "Chat-partial environment expects exactly one prompt in prompt configuration, but received 2",
            ),
            (
                {
                    "components": [
                        {
                            "name": "agent",
                            "type": "AgentComponent",
                            "prompt_id": "agent_prompt",
                            "prompt_version": "^1.0.0",
                        }
                    ],
                    "prompts": [_INLINE_PROMPT],
                },
                "Chat-partial environment expects either inline or in repository prompt configuration, but received "
                "both",
            ),
            (
                {
                    "components": [
                        {
                            "name": "agent",
                            "type": "AgentComponent",
                            "prompt_version": "^1.0.0",
                        }
                    ]
                },
                "Field required",
            ),
        ],
        ids=[
            "no component",
            "two components",
            "another component type",
            "no component type",
            "two prompts",
            "inline and repository prompt",
            "prompt version without prompt id",
        ],
    )
    def test_a_config_that_breaks_a_rule_is_refused(
        self, build, version, content, message
    ):
        with pytest.raises(ValidationError, match=message):
            build({"version": version, "environment": "chat-partial", **content})

    @pytest.mark.parametrize(
        "content",
        [
            {"components": [{"name": "agent", "type": "AgentComponent"}]},
            {
                "components": [
                    {
                        "name": "agent",
                        "type": "AgentComponent",
                        "prompt_id": "agent_prompt",
                    }
                ],
                "prompts": [_INLINE_PROMPT],
            },
            {
                "components": [
                    {
                        "name": "agent",
                        "type": "AgentComponent",
                        "prompt_id": "agent_prompt",
                        "prompt_version": "^1.0.0",
                    }
                ]
            },
        ],
        ids=["no prompt", "inline prompt", "repository prompt"],
    )
    def test_a_config_that_keeps_the_rules_validates(self, build, version, content):
        config = build({"version": version, "environment": "chat-partial", **content})

        assert config.components == content["components"]

    def test_other_environments_keep_their_own_rules(self, build, version):
        components = [
            {"name": "one", "type": "AgentComponent"},
            {"name": "two", "type": "OneOffComponent"},
        ]

        config = build(
            {
                "version": version,
                "environment": "ambient",
                "components": components,
                "routers": [{"from": "one", "to": "two"}, {"from": "two", "to": "end"}],
                "flow": {"entry_point": "one"},
            }
        )

        assert config.components == components


class TestToConfig:
    """Test FlowConfig.to_config() and the completion PartialFlowConfig overrides it with."""

    @staticmethod
    def _make_partial_config(**overrides) -> PartialFlowConfig:
        return PartialFlowConfig(
            version="v1",
            environment="chat-partial",
            components=[{"name": "chat_agent", "type": "AgentComponent"}],
            **overrides,
        )

    def test_a_full_config_is_already_complete(self):
        config = FlowConfig(
            flow=FlowConfigMetadata(entry_point="agent"),
            components=[{"name": "agent", "type": "AgentComponent"}],
            routers=[{"from": "agent", "to": "end"}],
            environment="ambient",
            version="v1",
        )

        assert config.to_config() is config

    def test_a_partial_config_completes_into_a_full_one(self):
        assert type(self._make_partial_config().to_config()) is FlowConfig

    @pytest.mark.parametrize(
        "overrides", [{}, {"routers": []}], ids=["omitted", "declared empty"]
    )
    def test_routers_default_to_the_entry_component_routing_to_end(self, overrides):
        completed = self._make_partial_config(**overrides).to_config()

        assert completed.routers == [{"from": "chat_agent", "to": "end"}]

    def test_declared_routers_are_kept(self):
        routers = [{"from": "chat_agent", "to": "abort"}]

        assert self._make_partial_config(routers=routers).to_config().routers == routers

    def test_entry_point_defaults_to_the_single_component(self):
        completed = self._make_partial_config().to_config()

        assert completed.flow == FlowConfigMetadata(
            entry_point="chat_agent", inputs=None
        )

    def test_entry_point_default_keeps_declared_inputs(self):
        flow = FlowConfigMetadata(
            inputs=[{"category": "file", "input_schema": {"path": {"type": "string"}}}]
        )

        completed = self._make_partial_config(flow=flow).to_config()

        assert completed.flow.entry_point == "chat_agent"
        assert completed.flow.inputs == flow.inputs

    def test_declared_entry_point_is_kept(self):
        flow = FlowConfigMetadata(entry_point="chat_agent")

        assert self._make_partial_config(flow=flow).to_config().flow is flow

    def test_components_pass_through_untouched(self):
        component = {
            "name": "chat_agent",
            "type": "AgentComponent",
            "pre_approved_tools": ["read_file"],
        }
        config = PartialFlowConfig(
            version="v1", environment="chat-partial", components=[dict(component)]
        )

        assert config.to_config().components == [component]

    def test_the_partial_config_is_not_mutated(self):
        config = self._make_partial_config()

        config.to_config()

        assert config.flow is None
        assert config.routers is None

    def test_the_registry_id_survives_completing_a_partial_config(
        self, feature_flow_roots
    ):
        partial = PartialFlowConfig.from_yaml_config(
            "duo_permissions_assistant", "1.0.0"
        )
        assert partial.environment == "chat-partial"

        config = partial.to_config()

        assert isinstance(config, FlowConfig)
        assert not isinstance(config, PartialFlowConfig)
        assert config.config_id == "duo_permissions_assistant"
        assert config.config_version == "1.0.0"


class TestLoadComponentClass:
    """Test load_component_class function with ComponentRegistry."""

    def test_load_component_class_success(self, component_registry_instance_type):
        """Test loading existing component class successfully from registry."""

        class TestComponent(BaseComponent):
            def attach(self, graph: StateGraph, router: RouterProtocol) -> None: ...

            def __entry_hook__(self) -> Annotated[str, "Components entry node name"]:
                return "mock"

        registry = component_registry_instance_type()
        mock_component_class = TestComponent
        registry.register(mock_component_class, decorators=[])

        result = load_component_class("TestComponent")

        assert result is mock_component_class

    @pytest.mark.usefixtures("component_registry_instance_type")
    def test_load_component_class_not_found_raises_error(self):
        """Test loading non-existent component class raises TypeError."""
        with pytest.raises(KeyError):
            load_component_class("NonExistentComponent")


class TestVersionConstraintsByCategory:
    """Test BaseFlowConfig.version_constraints_by_category()."""

    @staticmethod
    def _make_config(**flow_kwargs):
        return FlowConfig(
            flow={"entry_point": "agent", **flow_kwargs},
            components=[{"name": "agent", "type": "AgentComponent"}],
            routers=[{"from": "agent", "to": "end"}],
            environment="ambient",
            version="v1",
        )

    def test_no_inputs_returns_empty_dict(self):
        """version_constraints_by_category returns empty dict when no inputs defined."""
        config = self._make_config()
        assert config.version_constraints_by_category() == {}

    def test_with_constraint(self):
        """version_constraints_by_category returns the declared constraint."""
        config = self._make_config(
            inputs=[
                {
                    "category": "agent_platform_standard_context",
                    "version_constraint": "^1.0.0",
                    "input_schema": {"primary_branch": {"type": "string"}},
                }
            ]
        )
        assert config.version_constraints_by_category() == {
            "agent_platform_standard_context": "^1.0.0"
        }

    def test_without_constraint_returns_none(self):
        """version_constraints_by_category returns None for inputs without a constraint."""
        config = self._make_config(
            inputs=[
                {
                    "category": "file",
                    "input_schema": {
                        "contents": {"type": "string"},
                        "file_name": {"type": "string"},
                    },
                }
            ]
        )
        assert config.version_constraints_by_category() == {"file": None}

    def test_mixed_constrained_and_unconstrained(self):
        """version_constraints_by_category handles a mix of constrained and unconstrained inputs."""
        config = self._make_config(
            inputs=[
                {
                    "category": "agent_platform_standard_context",
                    "version_constraint": "^1.1.0",
                    "input_schema": {"primary_branch": {"type": "string"}},
                },
                {
                    "category": "file",
                    "input_schema": {
                        "contents": {"type": "string"},
                        "file_name": {"type": "string"},
                    },
                },
            ]
        )
        assert config.version_constraints_by_category() == {
            "agent_platform_standard_context": "^1.1.0",
            "file": None,
        }


class TestShouldAutoInjectMcpTools:
    """Test BaseFlowConfig.should_auto_inject_mcp_tools()."""

    @staticmethod
    def _make_config(environment: Literal["ambient", "chat", "chat-partial"]):
        return FlowConfig(
            flow=FlowConfigMetadata(entry_point="agent"),
            components=[{"name": "agent", "type": "AgentComponent"}],
            routers=[{"from": "agent", "to": "end"}],
            environment=environment,
            version="v1",
        )

    @pytest.mark.parametrize(
        "environment,expected",
        [
            ("chat", True),
            ("ambient", False),
            ("chat-partial", True),
        ],
    )
    def test_should_auto_inject_mcp_tools_by_environment(self, environment, expected):
        """should_auto_inject_mcp_tools returns True for chat and chat-partial environments."""
        config = self._make_config(environment)
        assert config.should_auto_inject_mcp_tools() == expected


class TestListConfigs:
    """Test list_configs function functionality."""

    @pytest.fixture
    def sample_config_data(self):
        """Sample config data for testing."""
        return {
            "flow": {"entry_point": "test_agent"},
            "components": [
                {
                    "name": "test_agent",
                    "type": "AgentComponent",
                    "inputs": ["context:goal"],
                }
            ],
            "routers": [{"from": "test_agent", "to": "end"}],
            "environment": "chat",
            "version": "v1",
        }

    def test_list_configs_empty_directory(self, tmp_path):
        """Test list_configs returns empty list when no config files exist."""
        with (
            patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)),
        ):
            result = list_configs()
            assert not result

    def test_list_configs_single_valid_config(self, tmp_path, sample_config_data):
        """Test list_configs returns single config when one valid file exists."""
        config_file = tmp_path / "test_config" / "1.0.0.yml"
        config_file.parent.mkdir()
        with open(config_file, "w") as f:
            yaml.dump(sample_config_data, f)

        with (
            patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)),
        ):
            result = list_configs()

        assert len(result) == 1
        assert result[0]["flow_identifier"] == "test_config"
        assert result[0]["flow_version"] == "1.0.0"
        assert result[0]["version"] == "v1"
        assert result[0]["environment"] == "chat"
        assert "config" in result[0]
        config_data = json.loads(result[0]["config"])
        assert config_data["version"] == "v1"
        assert config_data["environment"] == "chat"

    @pytest.mark.parametrize(
        "flow_name",
        [
            "simple",
            "complex-name",
            "config_123",
            "nested_config_file",
        ],
    )
    def test_list_configs_various_flow_names(
        self, tmp_path, sample_config_data, flow_name
    ):
        """Test list_configs handles various valid flow directory names."""
        config_file = tmp_path / flow_name / "1.0.0.yml"
        config_file.parent.mkdir()
        with open(config_file, "w") as f:
            yaml.dump(sample_config_data, f)

        with (
            patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)),
        ):
            result = list_configs()

        assert len(result) == 1
        assert result[0]["flow_identifier"] == flow_name

    def test_list_configs_lists_a_chat_partial_config_without_routers(self, tmp_path):
        config_data = {
            "version": "v1",
            "environment": "chat-partial",
            "components": [{"name": "chat_agent", "type": "AgentComponent"}],
        }
        config_file = tmp_path / "assistant" / "1.0.0.yml"
        config_file.parent.mkdir()
        config_file.write_text(yaml.dump(config_data))

        with patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)):
            result = list_configs()

        assert [(c["flow_identifier"], c["environment"]) for c in result] == [
            ("assistant", "chat-partial")
        ]

    def test_list_configs_multiple_valid_configs(self, tmp_path):
        """Test list_configs returns multiple configs when multiple valid files exist."""
        configs_data = [
            {
                "flow": {"entry_point": "agent1"},
                "components": [{"name": "agent1", "type": "AgentComponent"}],
                "routers": [{"from": "agent1", "to": "end"}],
                "environment": "chat",
                "version": "v1",
            },
            {
                "flow": {"entry_point": "agent2"},
                "components": [{"name": "agent2", "type": "AgentComponent"}],
                "routers": [{"from": "agent2", "to": "end"}],
                "environment": "chat-partial",
                "version": "v1",
            },
            {
                "flow": {"entry_point": "agent3"},
                "components": [{"name": "agent3", "type": "AgentComponent"}],
                "routers": [{"from": "agent3", "to": "end"}],
                "environment": "ambient",
                "version": "v1",
            },
        ]

        for i, config_data in enumerate(configs_data):
            config_file = tmp_path / f"config_{i}" / "1.0.0.yml"
            config_file.parent.mkdir()
            with open(config_file, "w") as f:
                yaml.dump(config_data, f)

        with (
            patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)),
        ):
            result = list_configs()

        assert len(result) == 3
        names = {config["flow_identifier"] for config in result}
        assert names == {"config_0", "config_1", "config_2"}

        versions = {config["version"] for config in result}
        assert versions == {"v1"}

        environments = {config["environment"] for config in result}
        assert environments == {"chat", "chat-partial", "ambient"}

    @pytest.mark.parametrize(
        "invalid_content",
        [
            # Invalid YAML syntax
            "invalid: yaml: content: [unclosed",
            # Malformed YAML with unmatched brackets
            "flow:\n  - entry_point: test\n    missing_bracket: [",
            # Invalid YAML structure
            "- invalid\n  - structure\n    - with: mixed types",
        ],
    )
    def test_list_configs_skips_invalid_yaml_files(
        self, tmp_path, sample_config_data, invalid_content
    ):
        """Test list_configs skips files with invalid YAML and continues processing."""
        # Create one valid config
        valid_config_file = tmp_path / "valid_config" / "1.0.0.yml"
        valid_config_file.parent.mkdir()
        with open(valid_config_file, "w") as f:
            yaml.dump(sample_config_data, f)

        # Create one invalid config
        invalid_config_file = tmp_path / "invalid_config" / "1.0.0.yml"
        invalid_config_file.parent.mkdir()
        with open(invalid_config_file, "w") as f:
            f.write(invalid_content)

        with (
            patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)),
        ):
            result = list_configs()

        # Should only return the valid config, skipping the invalid one
        assert len(result) == 1
        assert result[0]["flow_identifier"] == "valid_config"

    def test_list_configs_skips_files_with_io_errors(
        self, tmp_path, sample_config_data
    ):
        """Test list_configs skips files that cause IO errors and continues processing."""
        # Create one valid config
        valid_config_file = tmp_path / "valid_config" / "1.0.0.yml"
        valid_config_file.parent.mkdir()
        with open(valid_config_file, "w") as f:
            yaml.dump(sample_config_data, f)

        # Create another valid config
        another_config_file = tmp_path / "another_config" / "1.0.0.yml"
        another_config_file.parent.mkdir()
        with open(another_config_file, "w") as f:
            yaml.dump(sample_config_data, f)

        # Mock IOError for one specific file
        original_open = open

        def mock_open(file, *args, **kwargs):
            if "another_config" in str(file) and "r" in args:
                raise IOError("Mocked IO error")
            return original_open(file, *args, **kwargs)

        with (
            patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)),
        ):
            with patch("builtins.open", side_effect=mock_open):
                result = list_configs()

        # Should only return the config that didn't have IO error
        assert len(result) == 1
        assert result[0]["flow_identifier"] == "valid_config"

    def test_list_configs_ignores_non_yml_files(self, tmp_path, sample_config_data):
        """Test list_configs only processes versioned 1.0.0.yml files, ignoring other file types."""
        # Create valid YAML config in versioned subdirectory
        yml_config = tmp_path / "config" / "1.0.0.yml"
        yml_config.parent.mkdir()
        with open(yml_config, "w") as f:
            yaml.dump(sample_config_data, f)

        # Create files with other extensions
        other_files = [
            ("config.yaml", yaml.dump(sample_config_data, default_flow_style=False)),
            ("config.json", json.dumps(sample_config_data)),
            ("config.txt", "some text content"),
            ("README.md", "# README"),
            ("config.py", "config = {}"),
        ]

        for filename, content in other_files:
            file_path = tmp_path / filename
            with open(file_path, "w") as f:
                f.write(content)

        with (
            patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)),
        ):
            result = list_configs()

        # Should only return the .yml file
        assert len(result) == 1
        assert result[0]["flow_identifier"] == "config"

    def test_list_configs_json_serialization(self, tmp_path):
        """Test that list_configs properly serializes complex config structures to JSON."""
        complex_config = {
            "flow": {"entry_point": "complex_agent"},
            "components": [
                {
                    "name": "complex_agent",
                    "type": "AgentComponent",
                    "inputs": ["context:goal"],
                    "nested_config": {
                        "params": {"value": 42, "enabled": True},
                        "list_param": [1, 2, "string", {"nested": "object"}],
                    },
                }
            ],
            "routers": [
                {
                    "from": "complex_agent",
                    "to": "end",
                    "conditions": ["param1", "param2"],
                }
            ],
            "environment": "ambient",
            "version": "v1",
        }

        config_file = tmp_path / "complex_config" / "1.0.0.yml"
        config_file.parent.mkdir()
        with open(config_file, "w") as f:
            yaml.dump(complex_config, f)

        with (
            patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)),
        ):
            result = list_configs()

        assert len(result) == 1
        config_result = result[0]

        # Verify that the config JSON is valid and contains expected data
        parsed_config = json.loads(config_result["config"])
        assert parsed_config["components"][0]["nested_config"]["params"]["value"] == 42
        assert (
            parsed_config["components"][0]["nested_config"]["params"]["enabled"] is True
        )
        assert parsed_config["components"][0]["nested_config"]["list_param"] == [
            1,
            2,
            "string",
            {"nested": "object"},
        ]
        assert parsed_config["routers"][0]["conditions"] == ["param1", "param2"]

    def test_list_configs_handles_missing_optional_fields(self, tmp_path):
        """Test list_configs works with configs that have only required fields."""
        minimal_config = {
            "flow": {"entry_point": "minimal_agent"},
            "components": [{"name": "minimal_agent", "type": "AgentComponent"}],
            "routers": [{"from": "minimal_agent", "to": "end"}],
            "environment": "ambient",
            "version": "v1",
        }

        config_file = tmp_path / "minimal_config" / "1.0.0.yml"
        config_file.parent.mkdir()
        with open(config_file, "w") as f:
            yaml.dump(minimal_config, f)

        with (
            patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)),
        ):
            result = list_configs()

        assert len(result) == 1
        assert result[0]["flow_identifier"] == "minimal_config"
        assert result[0]["version"] == "v1"
        assert result[0]["environment"] == "ambient"

        # Verify JSON config is valid
        parsed_config = json.loads(result[0]["config"])
        assert parsed_config == minimal_config

    def test_list_configs_multiple_versions_of_same_flow(self, tmp_path):
        """Test list_configs discovers all versions of the same flow."""
        config_v1 = {
            "flow": {"entry_point": "agent"},
            "components": [{"name": "agent", "type": "AgentComponent"}],
            "routers": [{"from": "agent", "to": "end"}],
            "environment": "chat",
            "version": "v1",
        }
        config_v2 = {
            "flow": {"entry_point": "agent_v2"},
            "components": [{"name": "agent_v2", "type": "AgentComponent"}],
            "routers": [{"from": "agent_v2", "to": "end"}],
            "environment": "chat",
            "version": "v1",
        }

        flow_dir = tmp_path / "my_flow"
        flow_dir.mkdir()
        (flow_dir / "1.0.0.yml").write_text(yaml.dump(config_v1))
        (flow_dir / "2.0.0.yml").write_text(yaml.dump(config_v2))

        with patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)):
            result = list_configs()

        assert len(result) == 2
        versions = {r["flow_version"] for r in result}
        assert versions == {"1.0.0", "2.0.0"}
        assert all(r["flow_identifier"] == "my_flow" for r in result)

    def test_list_configs_ignores_non_yml_in_flow_dirs(
        self, tmp_path, sample_config_data
    ):
        """Test list_configs only picks up .yml files inside flow directories."""
        flow_dir = tmp_path / "my_flow"
        flow_dir.mkdir()
        (flow_dir / "1.0.0.yml").write_text(yaml.dump(sample_config_data))
        (flow_dir / "README.md").write_text("# Notes")
        (flow_dir / "config.json").write_text("{}")

        with patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)):
            result = list_configs()

        assert len(result) == 1
        assert result[0]["flow_version"] == "1.0.0"


class TestFromYamlConfigVersionResolution:
    """Test from_yaml_config with version constraints (semver resolution)."""

    @pytest.fixture()
    def flow_dir(self, tmp_path):
        """Create a flow directory with multiple version files."""
        d = tmp_path / "myflow"
        d.mkdir()
        return d

    @staticmethod
    def _write_config(path, environment="ambient"):
        config_data = {
            "flow": {"entry_point": "agent"},
            "components": [{"name": "agent", "type": "AgentComponent"}],
            "routers": [{"from": "agent", "to": "end"}],
            "environment": environment,
            "version": "v1",
        }
        path.write_text(yaml.dump(config_data))

    def test_exact_version(self, tmp_path, flow_dir):
        self._write_config(flow_dir / "2.0.0.yml")
        with patch.object(FlowConfig, "DIRECTORY_PATH", tmp_path):
            result = FlowConfig.from_yaml_config("myflow", "2.0.0")
        assert result.environment == "ambient"
        assert result.resolved_version == "2.0.0"

    def test_caret_constraint_picks_highest(self, tmp_path, flow_dir):
        self._write_config(flow_dir / "1.0.0.yml", environment="ambient")
        self._write_config(flow_dir / "1.2.0.yml", environment="chat")
        self._write_config(flow_dir / "2.0.0.yml", environment="chat-partial")
        with patch.object(FlowConfig, "DIRECTORY_PATH", tmp_path):
            result = FlowConfig.from_yaml_config("myflow", "^1.0.0")
        assert result.environment == "chat"
        assert result.resolved_version == "1.2.0"

    def test_tilde_constraint(self, tmp_path, flow_dir):
        self._write_config(flow_dir / "1.0.0.yml", environment="ambient")
        self._write_config(flow_dir / "1.0.5.yml", environment="chat")
        self._write_config(flow_dir / "1.1.0.yml", environment="chat-partial")
        with patch.object(FlowConfig, "DIRECTORY_PATH", tmp_path):
            result = FlowConfig.from_yaml_config("myflow", "~1.0.0")
        assert result.environment == "chat"
        assert result.resolved_version == "1.0.5"

    def test_no_compatible_version_raises(self, tmp_path, flow_dir):
        self._write_config(flow_dir / "1.0.0.yml")
        with patch.object(FlowConfig, "DIRECTORY_PATH", tmp_path):
            with pytest.raises(ValueError, match="No version matching"):
                FlowConfig.from_yaml_config("myflow", "^2.0.0")

    def test_range_constraint_excludes_prerelease(self, tmp_path, flow_dir):
        self._write_config(flow_dir / "1.0.0.yml", environment="ambient")
        self._write_config(flow_dir / "1.1.0-rc1.yml", environment="chat")
        with patch.object(FlowConfig, "DIRECTORY_PATH", tmp_path):
            result = FlowConfig.from_yaml_config("myflow", "^1.0.0")
        assert result.environment == "ambient"
        assert result.resolved_version == "1.0.0"

    def test_exact_prerelease_still_works(self, tmp_path, flow_dir):
        self._write_config(flow_dir / "1.1.0-rc1.yml", environment="chat")
        with patch.object(FlowConfig, "DIRECTORY_PATH", tmp_path):
            result = FlowConfig.from_yaml_config("myflow", "1.1.0-rc1")
        assert result.environment == "chat"
        assert result.resolved_version == "1.1.0-rc1"

    def test_default_version_used_when_none(self, tmp_path, flow_dir):
        self._write_config(flow_dir / "1.0.0.yml")
        with patch.object(FlowConfig, "DIRECTORY_PATH", tmp_path):
            result = FlowConfig.from_yaml_config("myflow")
        assert result.environment == "ambient"
        assert result.resolved_version == "1.0.0"


def _shipped_v1_configs():
    """Legacy root plus moved features' config/ dirs, matching test_configs.py."""
    return sorted(FlowConfig.DIRECTORY_PATH.glob("*/*.yml")) + sorted(
        default_features_dir().glob("*/*/config/*.yml")
    )


def _flow_label(config_file):
    flow = config_file.parent
    if flow.name == "config":
        flow = flow.parent
    return f"{flow.name}/{config_file.stem}"


class TestShippedConfigRouterIndentation:
    """Regression guard for the 2026-06-23 resolve_sast_vulnerability incident.

    A ``default_route`` indented as a sibling of ``routes:`` (a child of
    ``condition`` rather than an entry inside ``routes``) is silently dropped:
    the parser in ``flows/base.py`` only iterates ``condition["routes"]``. The
    affected router then has no default branch and raises ``KeyError`` when the
    routing input matches none of the explicit routes. This walks every shipped
    v1 flow config and fails if any router reintroduces that misindentation.
    """

    def test_no_router_defines_default_route_outside_routes(self):
        offenders = []

        for config_file in _shipped_v1_configs():
            config = yaml.safe_load(config_file.read_text())
            for router in (config or {}).get("routers", []) or []:
                condition = router.get("condition")
                if (
                    isinstance(condition, dict)
                    and BaseRouter.DEFAULT_ROUTE in condition
                ):
                    offenders.append(
                        f"{_flow_label(config_file)} "
                        f"(router from '{router.get('from')}'): "
                        f"'{BaseRouter.DEFAULT_ROUTE}' is a sibling of 'routes:' and "
                        "will be ignored — nest it inside 'routes:'."
                    )

        assert not offenders, "Misindented default_route(s) found:\n" + "\n".join(
            offenders
        )


class TestShippedConfigOptionalStateLookups:
    """Regression guard for the no-MR ``KeyError`` in the fix_pipeline flows.

    ``IOKey.value_from_state`` resolves non-optional subkeys with ``current[key]``,
    which raises when the key is absent. Collectors omit whole context envelopes
    (rather than sending them with blank values), so any config that reads a
    subkey of an envelope that is not always present must mark the lookup
    ``optional: True``. Without it the flow raises ``KeyError`` on the outer
    envelope name — for fix_pipeline this happened in the first router, before
    any agent ran, surfacing only as a generic error message.

    ``merge_request`` is the known-omitted envelope: a pipeline can fail with no
    associated merge request. This walks every shipped v1 flow config and fails
    if a router condition or component input reads into it without ``optional``.
    """

    ALWAYS_OPTIONAL_PREFIX = "context:inputs.merge_request."

    def test_router_conditions_reading_merge_request_are_optional(self):
        """Every router condition reading into merge_request must be optional."""
        offenders = []

        for config_file in _shipped_v1_configs():
            config = yaml.safe_load(config_file.read_text()) or {}
            for router in config.get("routers") or []:
                condition = router.get("condition")
                if not isinstance(condition, dict):
                    continue

                spec = condition.get("input")
                # The plain-string form has no way to express optionality, so it
                # is always unsafe for a possibly-absent envelope.
                if isinstance(spec, str):
                    if spec.startswith(self.ALWAYS_OPTIONAL_PREFIX):
                        offenders.append(
                            f"{_flow_label(config_file)} (router from "
                            f"'{router.get('from')}'): reads '{spec}' as a plain "
                            "string; use the mapping form with optional: True"
                        )
                elif isinstance(spec, dict):
                    from_ = spec.get("from", "")
                    if from_.startswith(self.ALWAYS_OPTIONAL_PREFIX) and not spec.get(
                        "optional"
                    ):
                        offenders.append(
                            f"{_flow_label(config_file)} (router from "
                            f"'{router.get('from')}'): reads '{from_}' without "
                            "optional: True"
                        )

        assert not offenders, (
            "Router condition(s) may raise KeyError when the merge_request "
            "context is absent:\n" + "\n".join(offenders)
        )

    def test_component_inputs_reading_merge_request_are_optional(self):
        """Every component input reading into merge_request must be optional."""
        offenders = []

        for config_file in _shipped_v1_configs():
            config = yaml.safe_load(config_file.read_text()) or {}
            for component in config.get("components") or []:
                for input_spec in component.get("inputs") or []:
                    if not isinstance(input_spec, dict):
                        continue
                    from_ = input_spec.get("from", "")
                    if from_.startswith(
                        self.ALWAYS_OPTIONAL_PREFIX
                    ) and not input_spec.get("optional"):
                        offenders.append(
                            f"{_flow_label(config_file)} "
                            f"(component '{component.get('name')}'): reads "
                            f"'{from_}' without optional: True"
                        )

        assert not offenders, (
            "Component input(s) may raise KeyError when the merge_request "
            "context is absent:\n" + "\n".join(offenders)
        )


class TestToolKeys:
    """A flow uses `tools:` or `toolset:` in its components, not both, and `tools:` holds valid selectors."""

    @staticmethod
    def _make_config(*components: dict, **fields) -> FlowConfig:
        return FlowConfig(
            flow=FlowConfigMetadata(entry_point=components[0]["name"]),
            components=list(components),
            routers=[],
            environment="chat",
            version="v1",
            **fields,
        )

    @pytest.mark.parametrize(
        "toolset_component",
        [
            {"name": "b", "type": "OneOffComponent", "toolset": ["read_file"]},
            # It gets the automatic MCP tools, like a `toolset:` component.
            {"name": "b", "type": "AgentComponent"},
        ],
    )
    def test_components_on_both_keys_are_a_config_error(self, toolset_component):
        with pytest.raises(ValidationError) as exc:
            self._make_config(
                {"name": "a", "type": "AgentComponent", "tools": []},
                toolset_component,
            )

        assert (
            'A flow can use "tools" or "toolset" in its components, not both: '
            "\"tools\" in ['a'], \"toolset\" in ['b']. "
            'An AgentComponent with neither key counts as "toolset".'
        ) in str(exc.value)

    def test_one_component_with_both_keys_is_a_config_error(self):
        with pytest.raises(ValidationError, match='"tools" or "toolset"'):
            self._make_config(
                {"name": "a", "type": "AgentComponent", "tools": [], "toolset": []}
            )

    def test_a_tool_name_step_does_not_count(self):
        self._make_config(
            {"name": "a", "type": "AgentComponent", "tools": []},
            {"name": "b", "type": "DeterministicStepComponent", "tool_name": "x"},
        )

    def test_subagents_from_include_do_not_count(self):
        ref = {"source": "workspace", "item_type": "agent_template", "item_id": "*"}

        self._make_config(
            {
                "name": "a",
                "type": "AgentComponent",
                "tools": [{"server": "gitlab", "name": ["read_file"]}],
                "subagents": [ref],
            },
            include=[ref],
        )

    def test_an_invalid_selector_is_a_config_error(self):
        with pytest.raises(ValidationError) as exc:
            self._make_config(
                {"name": "a", "type": "AgentComponent", "tools": []},
                {
                    "name": "b",
                    "type": "AgentComponent",
                    "tools": [{"server": "jira", "name": ["x"]}],
                },
            )

        assert (
            'Component "b": "server" must be "gitlab", "orbit" or "slack", got \'jira\''
            in str(exc.value)
        )
