# Adding a New Tool to Duo Workflow Service

From phase 1 of the plan, a new tool that reads or writes GitLab data goes in the GitLab MCP server
([rule 6](https://handbook.gitlab.com/handbook/engineering/architecture/design-documents/mcp_server_ssot_for_dap_tools/#rules-that-apply-everywhere)).
Before phase 1, an MCP-only tool doesn't reach sessions where the `mcp_client` feature flag or the
**Allow external MCP tools** setting is off. See the [MCP server development docs](https://docs.gitlab.com/development/duo_agent_platform/mcp/).

This guide covers the tools that belong in Duo Workflow Service: tools that don't read or write GitLab data, such
as file system and command tools that run through the executor, and tools that call an external service, such as
`gitlab_support_kb_search`. Until phase 1 ships, it also covers tools that read or write GitLab data, because an
MCP-only tool doesn't reach every session. For a quick reference, use
[this merge request](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/7443)
to see the AI Gateway changes for a tool that calls an external service. It has no Rails companion MR, so also follow
[step 8](#8-register-the-tool-in-rails-ai-catalog). You can continue reading to understand more complex cases.

This guide provides step-by-step instructions for implementing and integrating a new tool into the GitLab Duo Workflow
Service.

## Introduction

Tools enable AI agents in the GitLab Duo Workflow Service to interact with GitLab resources, manipulate files, execute
commands, and perform various actions. Each tool has a specific purpose with defined inputs and outputs.

This guide covers how to create and integrate new tools into the Duo Workflow Service, including design considerations,
implementation details, and best practices.

## Implementation Steps

### 1. Create the Tool Class

1. **Choose the Right Location**:
   - Create a new file in `duo_workflow_service/tools/` for a new category of tools
   - Or add to an existing file for related functionality

1. **Define Input Schema**:
   Create a Pydantic model for your tool's input parameters:

   ```python
   from pydantic import BaseModel, Field

   class YourToolInput(BaseModel):
       param1: str = Field(description="Description of the first parameter")
       param2: int = Field(description="Description of the second parameter")
       optional_param: str = Field(None, description="Description of an optional parameter")
   ```

1. **Implement the Tool Class**:
   Extend the `DuoBaseTool` class:

   ```python
   from typing import Type

   from duo_workflow_service.tools.duo_base_tool import DuoBaseTool
   from contract import contract_pb2
   from duo_workflow_service.executor.action import _execute_action

   class YourTool(DuoBaseTool):
       name: str = "your_tool_name"
       description: str = """
       Detailed description of what your tool does.
       Include usage examples and any important notes.
       """
       args_schema: Type[BaseModel] = YourToolInput  # type: ignore

       async def _execute(self, param1: str, param2: int, optional_param: str = None) -> str:
           # Implement the tool logic here

           # If interacting with the executor:
           return await _execute_action(
               self.metadata,  # type: ignore
               contract_pb2.Action(
                   yourToolAction=contract_pb2.YourToolAction(
                       param1=param1,
                       param2=param2,
                       optionalParam=optional_param or "",
                   )
               ),
           )

           # If interacting with GitLab API:
           # result = await self.gitlab_client.make_request(...)
           # return result

       def format_display_message(self, args: YourToolInput) -> str:
           # Format a user-friendly message for the UI
           return f"Performing action with {args.param1}"
   ```

### 2. Tool Response Truncation

**All tools have automatic response truncation applied.**

- **Max length**: Configured in [tool_output_manager](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/blob/main/duo_workflow_service/tools/tool_output_manager.py)
- **Behavior**: Only the **first N characters** of your tool's response are kept. Content beyond this limit is truncated and structured by [truncate_tool_response](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/blob/main/duo_workflow_service/tools/duo_base_tool.py)
- **Action required**: Structure your tool output to put the most important information **at the beginning**

**Example:**

- ✅ Good: Return summary first, then details
- ✅ Good: Support pagination/chunking - allow retrieving results in multiple calls
- ❌ Bad: Return logs/metadata first, then important results at the end
- ❌ Bad: Return one massive output that gets truncated

The current limit is large enough for most use cases. If your tool response is being truncated:

1. **First**, review and optimize your tool's output format (summarize, paginate, or restructure)
1. **Only** raise a discussion about increasing the limit if no other implementation approach is feasible

Adjusting your tool implementation is preferred over increasing the global limit.

### 3. Update Protocol Buffers (if needed)

Some new tools will require new or updated behavior from the Duo Workflow Executor. If this is the case you'll need to
roll out these changes over multiple steps. This is usually means:

1. Update the protocol buffer definition
1. Update the protocol buffer library in the 2 executors
1. Release the new executors
1. Update Duo Workflow Service to use the new protocol buffers (including adding the tool)

To update the protocol buffer definitions:

1. **Edit Contract Definition**:
   Modify `contract/contract.proto` to add your new action:

   ```protobuf
   message YourToolAction {
     string param1 = 1;
     int32 param2 = 2;
     string optional_param = 3;
   }

   message Action {
     // Existing actions...
     oneof action {
       // Other actions...
       YourToolAction yourToolAction = 123; // Use next available number
     }
   }
   ```

1. **Generate Protobuf Files**:

   ```shell
   make gen-proto
   ```

### 4. Tool Supersession (Optional)

If you're creating a new implementation of an existing tool that should replace it, you can use the **supersession mechanism**.
This ensures that when the new tool implementation is available, the old tool's implementation is replaced while the tool name be the same. This will avoid introducing breaking changes.

#### When to Use Supersession

Use supersession when:

- Creating a backward-compatible replacement for an existing tool
- The new tool provides the same functionality with improvements
- You want to gradually migrate users from the old tool to the new one

#### How to Implement Supersession

1. **Add the `supersedes` class variable** to your new tool:

   ```python
   from typing import ClassVar, Optional, Type
   from duo_workflow_service.tools.duo_base_tool import DuoBaseTool

   class NewTool(DuoBaseTool):
       name: str = "old_tool_name"  # The tool name should be the same as the superseded to avoid breaking changes
       description: str = "Improved version of the old tool"
       supersedes: ClassVar[Optional[Type[DuoBaseTool]]] = OldTool  # Reference the old tool class

       async def _execute(self, ...):
           # Implementation
           pass
   ```

1. **Preapproval and Privilege Inheritance**:
   - The new tool automatically inherits the **preapproval status** from the superseded tool
   - The new tool inherits the **privilege requirements** from the superseded tool
   - This means if the old tool was preapproved, the new tool will be too
   - No additional configuration is needed in `tools_registry.py`

1. **What changes?**:
   - Only the tool implementation is replaced, all the other keep the same.

#### Example: ShellCommand Superseding RunCommand

See `duo_workflow_service/tools/command.py` for a real example:

```python
class ShellCommand(DuoBaseTool):
    name: str = "run_command" # keep the name the same as `RunCommand`
    description: str = "Runs a shell command and returns its output."
    args_schema: Type[BaseModel] = ShellCommandInput
    supersedes: ClassVar[Optional[Type[DuoBaseTool]]] = RunCommand  # Declares it supersedes RunCommand
    required_capability: ClassVar[str] = "shell_command"  # Also capability-dependent (see next section)

    async def _execute(self, command: str) -> str:
        # Implementation
        pass
```

In this case:

- `ShellCommand` replaces `RunCommand`
- Tool name keep the same
- If `RunCommand` was preapproved, `ShellCommand` will be too
- Only one of these tools will be available at runtime

### 5. Capability-Dependent Tools (Optional)

For backward compatibility with older clients, you can make a tool **capability-dependent**. This means the tool is only
enabled when the client explicitly declares support for it via `clientCapabilities` in the gRPC request.

#### When to Use Capability-Dependent Tools

Use this pattern when:

- Adding a new tool that older clients don't support
- You want to ensure clients have the necessary executor support before enabling the tool

#### How to Implement Capability-Dependent Tools

1. **Add the `required_capability` class variable** to your tool:

   ```python
   from typing import ClassVar
   from duo_workflow_service.tools.duo_base_tool import DuoBaseTool

   class YourNewTool(DuoBaseTool):
       name: str = "your_new_tool"
       description: str = "A new tool that requires client support"
       required_capability: ClassVar[str] = "your_capability_name"  # Capability name

       async def _execute(self, ...):
           # Implementation
           pass
   ```

1. **Add the tool to `_CAPABILITY_DEPENDENT_TOOLS`** in `duo_workflow_service/components/tools_registry.py`:

   ```python
   _CAPABILITY_DEPENDENT_TOOLS: list[Type[BaseTool]] = [
       YourNewTool,
       # Other capability-dependent tools...
   ]
   ```

1. **Client Declaration**:
   - Clients declare their capabilities in the gRPC request via `clientCapabilities`
   - The server checks if the client has the required capability using `is_client_capable()`
   - The tool is only added to the registry if the capability is present
   - **Important**: When adding a new capability, ensure all clients that will use it declare support:
      - If requests come through **workhorse** (e.g., GitLab LSP with WebSocket connection): Update
        `ClientCapabilities` in workhorse (`workhorse/internal/ai_assist/duoworkflow/runner.go`) and in GitLab LSP. As
        documented in the workhorse code: "We intersect the capabilities of all parties and then new behavior can only
        depend on that behavior if it makes it all the way through."
      - For other clients: Ensure they include the capability in their `clientCapabilities` when making gRPC requests
   - Current capabilities include: `"shell_command"`, `"incremental_streaming"`

#### Important Notes

- **Capability name doesn't have to match tool name**: The `required_capability` string is independent of the tool name.
  For example, `ShellCommand` tool requires the `"shell_command"` capability, but they could have different names.
- **Preapproval inheritance**: If your capability-dependent tool supersedes another tool, it inherits the preapproval
  status from the superseded tool
- **Error handling**: If a tool in `_CAPABILITY_DEPENDENT_TOOLS` doesn't define `required_capability`, the registry will
  raise a `RuntimeError` during initialization

#### Example: ShellCommand with Capability Requirement

From `duo_workflow_service/tools/command.py`:

```python
class ShellCommand(DuoBaseTool):
    name: str = "run_command"
    description: str = "Runs a shell command and returns its output."
    args_schema: Type[BaseModel] = ShellCommandInput
    supersedes: ClassVar[Optional[Type[DuoBaseTool]]] = RunCommand
    required_capability: ClassVar[str] = "shell_command"  # Client must support this

    async def _execute(self, command: str) -> str:
        return await _execute_action(
            self.metadata,
            contract_pb2.Action(
                runShellCommand=contract_pb2.RunShellCommand(command=command)
            ),
        )
```

In this case:

- The tool is only enabled if the client sends `clientCapabilities` containing `"shell_command"`
- It also supersedes `RunCommand`, so `RunCommand`'s implementation will be replaced when `ShellCommand` is enabled
- It inherits preapproval status from `RunCommand`

### 6. Register the Tool

It is critical for security that tools are categorized by their capabilities. These categories are not for code
organization but for security and safety purposes. Our `read_write_files` and `read_only_gitlab` are the only tools that
don't usually require approval and as such these lists should not contain any risky behavior. Any additions to those
lists requires an appsec approval and you should explain clearly what the new tool can do and the risks if this tool is
called without user approval by an agent misled by prompt injection.

Add your tool to the appropriate list in `duo_workflow_service/components/tools_registry.py`:

```python
from duo_workflow_service.tools.your_tool_file import YourTool

# For read-only tools
_READ_ONLY_GITLAB_TOOLS: list[Type[BaseTool]] = [
    # Existing tools...
    YourTool,
]

# For read-write tools
_AGENT_PRIVILEGES: dict[str, list[Type[BaseTool]]] = {
    "read_write_files": [
        # Existing tools...
    ],
    "use_git": [
        # Existing tools...
    ],
    "read_write_gitlab": [
        # Existing tools...
        YourTool,  # Add here if it modifies GitLab resources
    ],
    "read_only_gitlab": [
        # Existing tools...
        YourTool,  # Add here if it only reads GitLab resources
    ],
    "run_commands": [
        # Existing tools...
    ],
}
```

To limit a tool to some flows, set its `allowed_flows` class variable to the Flow Registry flow ids that can use it.
`None`, the default, means any flow. The limit applies only to tools granted by an agent privilege, and ListTools never
lists a tool that sets it.
A tool granted by an agent privilege must either set `allowed_flows`, or be cataloged and mapped in `gitlab-org/gitlab`
first and then added to `RAILS_GOVERNED_TOOL_NAMES` in `duo_workflow_service/components/governed_tool_names.py`, the
tools an administrator can govern in GitLab. `test_every_privilege_tool_is_governed_or_locked` fails otherwise, and
`check-governed-tool-names` fails a merge request that adds a name before `gitlab-org/gitlab` governs it.
A chat-partial flow loaded from the Flow Registry, such as `support_assistant`, runs with its registry ID, so it can use
a tool limited to it. An inline config has no registry ID and never can.
A workspace or AI Catalog agent never can either, even inside a flow the tool is limited to, because a customer
wrote it.

To make a tool opt-in per deployment, add an `is_deployed` classmethod that returns whether this deployment enabled it.
Read the setting inside the method, not at import, as `SupportKbSearch.is_deployed` does with
`AIGW_SUPPORT_KB_SEARCH__ENABLED`. Use it for a tool that sends user text to an external service, so a self-hosted
Duo Workflow Service offers it only when its administrator enables it. `ToolsRegistry` leaves out a tool whose `is_deployed` returns `False` and logs it
under `not_deployed_tools`. A flow that names the tool still runs, without it. Flow validation ignores the gate, so the
config validates on every deployment. `is_deployed` applies only to tools granted by an agent privilege, unlike
`is_available`, which applies to capability-dependent tools. Enable the setting for GitLab-operated deployments in
`.runway/duo-workflow-svc*`.

### 7. Add the Tool to Workflows

Add your tool to the appropriate workflow tool lists in:

- `duo_workflow_service/workflows/software_development/workflow.py` (for executor tools)
- `duo_workflow_service/workflows/chat/workflow.py` (for chat tools)

```python
EXECUTOR_TOOLS = [
    # Existing tools...
    "your_tool_name",
]

# Or for context builder tools
CONTEXT_BUILDER_TOOLS = [
    # Existing tools...
    "your_tool_name",
]
```

### 8. Register the Tool in Rails (AI Catalog)

The AI Catalog in `gitlab-org/gitlab` keeps its own built-in tool registry, independent of the AI Gateway's. A tool
that exists only in the AI Gateway works in flows that name it, but custom agents can't select it, and tool governance
skips it: admins can't create ask or deny rules for it. A read-only tool also stays pre-approved under the governance
ceiling, which is why `test_ceiling_exempt_tool_names_snapshot` asks you to check the Rails side before you update it.

Skip this step only for a write tool limited to specific flows with `allowed_flows`, such as the `bl_*` tools. Custom
agents can't run it, and the governance ceiling doesn't pre-approve a write tool, so no entry is needed. A read-only
tool limited with `allowed_flows` still needs this step: the governance ceiling pre-approves every tool in a read-only
privilege group whatever its flows, so admins can't create ask or deny rules for it until Rails maps it. The entry
lists a tool that custom agents can't run. For every other tool, open a companion MR in `gitlab-org/gitlab`:

1. **Add a catalog entry** to `ee/lib/ai/catalog/built_in_tool_definitions.rb` with an `id` one higher than the highest
   existing one, and the tool's `name`, `title`, and `description`. Never reuse a retired `id`, such as 87: the catalog
   persists tool selections by number. The `name` must match the tool's `name` in the AI Gateway.

1. **Add the tool to its privilege group** in `PRIVILEGE_GROUP_MAPPING` in `ee/lib/ai/tool_rules/registry.rb`, using
   the same group as `_AGENT_PRIVILEGES` in `tools_registry.py`. A tool that is intentionally ungoverned, such as an
   internal planning tool, goes in `UNGOVERNED_TOOLS` in the same file instead. The registry spec fails for a catalog
   tool that is in neither.

1. **Update the user docs**: the public tools table in `doc/user/duo_agent_platform/agents/tools.md`, keeping
   alphabetical order by title. Edit `doc/user/ai-governance/tool-governance.md` only for a write tool that defaults to
   **Always Allow**: add it to the table of those tools. A read-only tool needs no change there.

1. **Update the specs** that cover the catalog and registry.

Merge the AI Gateway MR first and the Rails MR after it deploys, so the catalog never offers a tool the AI Gateway can't
run. Cross-link the two MRs in their descriptions.

## Best Practices

1. **Follow Naming Conventions**:
   - Use descriptive names for your tool and input classes
   - Use snake_case for tool names (e.g., `get_file_content`, `update_issue`)
   - Use PascalCase for classes (e.g., `GetFileContent`, `UpdateIssue`)
   - **Note**: if you need to re-name a tool view the dedicated guide: [Renaming a tool](../docs/renaming_a_tool.md)

1. **Write Clear Documentation**:
   - Documentation is read by the LLM to determine when and how to call a tool
   - Documentation that is too verbose may waste time and input tokens
   - Documentation that is not clear enough may confuse an LLM
   - Provide detailed descriptions for your tool
   - Document parameters thoroughly with examples
   - Explain any side effects

1. **Security Considerations**:
   - Add the tool to the appropriate privilege group based on what it does
   - Consider whether the tool should
     require [human approval](https://handbook.gitlab.com/handbook/engineering/architecture/design-documents/duo_workflow/#how-agent-tool-set-is-being-defined-for-each-workflow-run)
     before execution
   - Configure tool security functions if needed - see [Tool Security Override Guide](../duo_workflow_service/security/TOOL_OVERRIDE_GUIDE.md)
     for instructions. **Note:** Customizing security functions requires AppSec approval before merging

1. **Performance**:
   - Keep tools focused on a single responsibility
   - Optimize for minimal API calls when possible
   - Use async properly to avoid blocking operations

1. **Error Handling - Tools Should Not Swallow Exceptions**:
   - Tool `_execute()` methods must not catch exceptions without re-raising them.
     When exceptions are swallowed, `ToolNodeWithErrorCorrection` cannot detect the
     failure and the agent loses its ability to self-correct.
   - **Don't** return `json.dumps({"error": ...})` as an error signal — raise a
     `ToolException` instead so upstream nodes handle errors properly.
   - Two custom pylint rules enforce this automatically:
     - **`W9002`** (`exception-swallowing-in-tool`): Fires when an `except` block in
       `_execute()` doesn't re-raise. Either let the exception propagate or catch-and-reraise.
     - **`W9003`** (`error-json-return-in-tool`): Fires when `_execute()` returns a
       `json.dumps({"error": ...})` payload. Use `raise ToolException(...)` instead.
   - These checks run in CI via the
     [`no_exception_swallowing_in_tools`](../lints/no_exception_swallowing_in_tools.py)
     pylint plugin.
   - See [issue #1974](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/issues/1974)
     for the full rationale.

   ```python
   # Good: let exceptions propagate
   async def _execute(self, path: str) -> str:
       result = await some_operation(path)
       return result

   # Good: catch and re-raise as ToolException
   async def _execute(self, path: str) -> str:
       try:
           result = await some_operation(path)
           return result
       except SomeSpecificError as e:
           raise ToolException(f"Operation failed: {e}") from e

   # Bad: swallows the exception (triggers W9002 + W9003)
   async def _execute(self, path: str) -> str:
       try:
           result = await some_operation(path)
           return result
       except Exception:
           return json.dumps({"error": "something went wrong"})
   ```

## Troubleshooting

### Common Issues

1. **Tool Not Appearing in Agent Interface**:
   - Verify the tool is registered in `tools_registry.py`
   - Check that the tool name is included in the appropriate workflow tool list
   - Ensure the workflow is using the tool created

1. **Tool Failing to Execute**:

1. **Protocol Buffer Errors**:
   - Make sure you've regenerated the protocol buffers with `make gen-proto`
   - Check that your action is properly defined in the proto file
   - Verify field numbers don't conflict with existing ones

1. **GitLab API permissions**:
   - When making calls to GitLab API, a 403 error indicates insufficient permissions.
   - To resolve this, ensure the endpoint allows the `ai_workflows` scope.
     See [MR](https://gitlab.com/gitlab-org/gitlab/-/merge_requests/193297) for more details.

### Tool Implementation Examples

- [Epic API Tool](https://gitlab.com/gitlab-org/gitlab/-/merge_requests/178085/diffs#2128623ff30bc6500f22d7daf419c3c604327984).

- [File System Tool refactoring](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/2555).
