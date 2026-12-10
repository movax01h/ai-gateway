import json
from pathlib import Path
from typing import Annotated
from unittest.mock import patch

import pytest
import yaml
from langgraph.graph import StateGraph
from pydantic import ValidationError

from duo_workflow_service.agent_platform.constants import METADATA_ONLY_FLOWS
from duo_workflow_service.agent_platform.experimental.components import (
    BaseComponent,
    RouterProtocol,
)
from duo_workflow_service.agent_platform.experimental.flows.flow_config import (
    FlowConfig,
    FlowConfigMetadata,
    PartialFlowConfig,
    config_from_data,
    list_configs,
    load_component_class,
    load_config,
)
from duo_workflow_service.agent_platform.v1.flows.flow_config import _safe_resolve


class TestFlowConfig:
    """Test FlowConfig class functionality."""

    def test_input_json_schemas_by_category_with_no_inputs(self):
        """Test input_json_schemas_by_category returns empty dict when no inputs defined."""
        config_data = {
            "flow": {"entry_point": "agent"},
            "components": [{"name": "agent", "type": "AgentComponent"}],
            "routers": [{"from": "agent", "to": "end"}],
            "environment": "remote",
            "version": "experimental",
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
            "environment": "remote",
            "version": "experimental",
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
            "environment": "remote",
            "version": "experimental",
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
            "environment": "remote",
            "version": "experimental",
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
            "environment": "remote",
            "version": "experimental",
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
            "environment": "remote",
            "version": "experimental",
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
            "environment": "remote",
            "version": "experimental",
        }

        config = FlowConfig(**config_data)

        assert config.flow.entry_point == "agent"
        assert len(config.components) == 1
        assert config.components[0]["name"] == "agent"
        assert len(config.routers) == 1
        assert config.environment == "remote"
        assert config.version == "experimental"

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
            "environment": "local",
            "version": "experimental",
        }

        config_file = tmp_path / "config" / "1.0.0.yml"
        config_file.parent.mkdir()

        with open(config_file, "w") as f:
            yaml.dump(config_data, f)

        with patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)):
            config = FlowConfig.from_yaml_config("config")

        assert config.flow.entry_point == "test_agent"
        assert config.environment == "local"
        assert config.version == "experimental"
        assert config.resolved_version == "1.0.0"

    def test_a_chat_partial_file_without_routers_loads_as_partial_config(
        self, tmp_path
    ):
        config_file = tmp_path / "assistant" / "1.0.0.yml"
        config_file.parent.mkdir()
        config_file.write_text(
            yaml.dump(
                {
                    "version": "experimental",
                    "environment": "chat-partial",
                    "components": [
                        {"name": "chat_agent", "type": "AgentComponent", "toolset": []}
                    ],
                }
            )
        )

        with patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)):
            config = load_config("assistant")

        assert type(config) is PartialFlowConfig
        assert config.routers is None
        assert config.flow is None
        assert config.resolved_version == "1.0.0"

        completed = config.to_config()
        assert type(completed) is FlowConfig
        assert completed.version == "experimental"
        assert completed.routers == [{"from": "chat_agent", "to": "end"}]
        assert completed.flow.entry_point == "chat_agent"
        assert completed.config_id == "assistant"

    @pytest.mark.parametrize(
        ("environment", "expected"),
        [
            ("chat-partial", PartialFlowConfig),
            ("chat", FlowConfig),
            ("ambient", FlowConfig),
            ("ide", FlowConfig),
        ],
        ids=["chat-partial", "chat", "ambient", "unlisted environment"],
    )
    def test_config_from_data_validates_as_the_class_the_environment_selects(
        self, environment, expected
    ):
        config = config_from_data(
            {
                "version": "experimental",
                "environment": environment,
                "components": [{"name": "agent", "type": "AgentComponent"}],
                "routers": [{"from": "agent", "to": "end"}],
                "flow": {"entry_point": "agent"},
            }
        )

        assert type(config) is expected
        assert type(config.to_config()) is FlowConfig

    def test_partial_config_relaxes_only_what_chat_partial_lets_authors_omit(self):
        """The mixin must not loosen ``FlowConfig``'s other fields (``version``, ``prompts``, …)."""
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

    def test_config_from_data_without_environment_fails_validation(self):
        with pytest.raises(ValidationError, match="environment"):
            config_from_data(
                {
                    "version": "experimental",
                    "components": [],
                    "routers": [],
                    "flow": {"entry_point": "agent"},
                }
            )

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
            "environment": "local",
            "version": "experimental",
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
            "environment": "local",
            "version": "experimental",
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
            "environment": "local",
            "version": "experimental",
        }

        config_path = tmp_path / safe_path / "1.0.0.yml"
        config_path.parent.mkdir(parents=True, exist_ok=True)

        with open(config_path, "w") as f:
            yaml.dump(config_data, f)

        with patch.object(FlowConfig, "DIRECTORY_PATH", Path(tmp_path)):
            config = FlowConfig.from_yaml_config(safe_path)
            assert config.flow.entry_point == "test_agent"


class TestShouldAutoInjectMcpTools:
    """Test FlowConfig.should_auto_inject_mcp_tools() for the experimental registry."""

    @staticmethod
    def _make_config(environment: str) -> FlowConfig:
        return FlowConfig(
            flow=FlowConfigMetadata(entry_point="agent"),
            components=[{"name": "agent", "type": "AgentComponent"}],
            routers=[{"from": "agent", "to": "end"}],
            environment=environment,
            version="experimental",
        )

    @pytest.mark.parametrize(
        "environment,expected",
        [
            ("chat", True),
            ("chat-partial", True),
            ("ide", True),
            ("remote", False),
            ("ambient", False),
        ],
    )
    def test_should_auto_inject_mcp_tools_by_environment(self, environment, expected):
        """should_auto_inject_mcp_tools returns True for chat, chat-partial, and ide environments."""
        config = self._make_config(environment)
        assert config.should_auto_inject_mcp_tools() == expected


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
            "environment": "test",
            "version": "experimental",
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
        assert result[0]["version"] == "experimental"
        assert result[0]["environment"] == "test"
        assert "config" in result[0]
        config_data = json.loads(result[0]["config"])
        assert config_data["version"] == "experimental"
        assert config_data["environment"] == "test"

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

    def test_list_configs_multiple_valid_configs(self, tmp_path):
        """Test list_configs returns multiple configs when multiple valid files exist."""
        configs_data = [
            {
                "flow": {"entry_point": "agent1"},
                "components": [{"name": "agent1", "type": "AgentComponent"}],
                "routers": [{"from": "agent1", "to": "end"}],
                "environment": "dev",
                "version": "experimental",
            },
            {
                "flow": {"entry_point": "agent2"},
                "components": [{"name": "agent2", "type": "AgentComponent"}],
                "routers": [{"from": "agent2", "to": "end"}],
                "environment": "prod",
                "version": "experimental",
            },
            {
                "flow": {"entry_point": "agent3"},
                "components": [{"name": "agent3", "type": "AgentComponent"}],
                "routers": [{"from": "agent3", "to": "end"}],
                "environment": "staging",
                "version": "experimental",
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
        assert versions == {"experimental"}

        environments = {config["environment"] for config in result}
        assert environments == {"dev", "prod", "staging"}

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
            "environment": "test",
            "version": "experimental",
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
            "environment": "test",
            "version": "experimental",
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
        assert result[0]["version"] == "experimental"
        assert result[0]["environment"] == "test"

        # Verify JSON config is valid
        parsed_config = json.loads(result[0]["config"])
        assert parsed_config == minimal_config


class TestRegistryIdentity:
    """A flow is metadata-only by its registry id, which only a registry load can set."""

    def test_bl_security_is_metadata_only(self):
        assert "bl_security" in METADATA_ONLY_FLOWS

    @pytest.mark.parametrize("flow_id", sorted(METADATA_ONLY_FLOWS))
    def test_every_metadata_only_flow_is_a_registry_flow(self, flow_id):
        # A misspelt id would silently leave the real flow exposing its text.
        versions = sorted((FlowConfig.DIRECTORY_PATH / flow_id).glob("*.yml"))

        assert versions
        for path in versions:
            config = FlowConfig.from_yaml_config(flow_id, path.stem)
            assert config.config_id == flow_id, path.name
            assert config.config_version == path.stem

    def test_a_config_built_directly_has_no_registry_id(self):
        config = FlowConfig(
            flow={},
            components=[],
            routers=[],
            environment="ambient",
            version="experimental",
        )

        assert config.config_id is None
        assert config.config_version is None

    def test_input_cannot_set_the_registry_id(self):
        config = FlowConfig(
            flow={},
            components=[],
            routers=[],
            environment="ambient",
            version="experimental",
            config_id="bl_security",
            _config_id="bl_security",
        )

        assert config.config_id is None
        assert "config_id" not in config.model_dump()
        assert "_config_id" not in config.model_dump()


class TestRequiresForEach:
    """A flow can declare that its ``for_each`` fan-outs must run."""

    def test_bl_security_requires_for_each(self):
        config = FlowConfig.from_yaml_config("bl_security", "1.0.0")

        assert config.requires_for_each is True

    def test_a_flow_does_not_require_for_each_by_default(self):
        config = FlowConfig(
            flow={},
            components=[],
            routers=[],
            environment="ambient",
            version="experimental",
        )

        assert config.requires_for_each is False


class TestToolKeys:
    """A flow uses `tools:` or `toolset:` in its components, not both, and `tools:` holds valid selectors."""

    @staticmethod
    def _make_config(*components: dict) -> FlowConfig:
        return FlowConfig(
            flow=FlowConfigMetadata(entry_point=components[0]["name"]),
            components=list(components),
            routers=[],
            environment="chat",
            version="experimental",
        )

    def test_components_on_both_keys_are_a_config_error(self):
        with pytest.raises(ValidationError) as exc:
            self._make_config(
                {"name": "a", "type": "AgentComponent", "tools": []},
                {"name": "b", "type": "AgentComponent", "toolset": ["read_file"]},
                {"name": "c", "type": "AgentComponent", "tools": []},
            )

        assert (
            'A flow can use "tools" or "toolset" in its components, not both: '
            "\"tools\" in ['a', 'c'], \"toolset\" in ['b']"
        ) in str(exc.value)

    @pytest.mark.parametrize(
        "key, entries",
        [
            ("tools", [{"server": "gitlab", "name": ["read_file"]}]),
            ("toolset", ["read_file"]),
        ],
    )
    def test_components_on_one_key_are_valid(self, key, entries):
        self._make_config(
            {"name": "a", "type": "AgentComponent", key: []},
            {"name": "b", "type": "AgentComponent", key: entries},
        )

    def test_an_agent_with_neither_key_counts_as_toolset(self):
        with pytest.raises(ValidationError, match="\"toolset\" in \\['b'\\]"):
            self._make_config(
                {"name": "a", "type": "AgentComponent", "tools": []},
                {"name": "b", "type": "AgentComponent"},
            )

    def test_a_component_with_neither_key_does_not_count(self):
        self._make_config(
            {"name": "a", "type": "AgentComponent", "tools": []},
            {"name": "b", "type": "DeterministicStepComponent", "tool_name": "x"},
            {"name": "c", "type": "OneOffComponent"},
        )

    @pytest.mark.parametrize(
        "entries, message",
        [
            (
                [{"server": "jira", "name": ["x"]}],
                '"server" must be "gitlab", "orbit" or "slack", got \'jira\'',
            ),
            (
                [{"server": "gitlab", "name": ["get_*"]}],
                '"name" takes exact tool names, got "get_*"',
            ),
        ],
    )
    def test_an_invalid_selector_is_a_config_error(self, entries, message):
        with pytest.raises(ValidationError) as exc:
            self._make_config(
                {"name": "a", "type": "AgentComponent", "tools": []},
                {"name": "b", "type": "AgentComponent", "tools": entries},
            )

        assert f'Component "b": {message}' in str(exc.value)
