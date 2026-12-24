import asyncio
import json
import re
import urllib
from enum import Enum
from itertools import chain
from typing import (
    Annotated,
    Any,
    Dict,
    List,
    Literal,
    NamedTuple,
    Optional,
    Tuple,
    Union,
    override,
)

import structlog
from langchain_core.tools import ToolException
from pydantic import StringConstraints

from duo_workflow_service.gitlab.resource_resolver import resolve_identifier_to_path
from duo_workflow_service.gitlab.url_parser import GitLabUrlParseError, GitLabUrlParser
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool
from duo_workflow_service.tools.version_compatibility import (
    get_gitlab_version,
    supports_agent_plan_readiness,
    supports_agent_plan_widget,
    supports_labels_by_name,
)
from duo_workflow_service.tools.work_items.queries.work_items import (
    CREATE_WORK_ITEM_MUTATION,
    GET_GROUP_LABELS_QUERY,
    GET_GROUP_WORK_ITEM_NOTES_QUERY,
    GET_GROUP_WORK_ITEM_QUERY,
    GET_PROJECT_LABELS_QUERY,
    GET_PROJECT_WORK_ITEM_NOTES_QUERY,
    GET_PROJECT_WORK_ITEM_QUERY,
    GET_WORK_ITEM_TYPE_BY_NAME_QUERY,
    LIST_GROUP_WORK_ITEMS_QUERY,
    LIST_PROJECT_WORK_ITEMS_QUERY,
    UPDATE_WORK_ITEM_MUTATION,
)
from duo_workflow_service.tools.work_items.version_compatibility import (
    get_query_variables_for_version,
    get_query_with_agent_plan_widget,
)

log = structlog.stdlib.get_logger(__name__)

# Supported group work item types in GitLab.
GROUP_ONLY_TYPES = {"Epic", "Objective", "Key Result"}
# WorkItemWidgetLinkedItemsCreateInput.MAX_WORK_ITEMS in GitLab.
LINKED_ITEMS_MAX_IDS = 10
_LINKED_ITEMS_LINK_TYPES = {"RELATED", "BLOCKED_BY", "BLOCKS"}
STATE_EVENT_MAPPING = {
    "closed": "CLOSE",
    "opened": "REOPEN",
}

TODO_ACTION_MAPPING = {
    "add": "ADD",
    "mark_as_done": "MARK_AS_DONE",
}

LABEL_ARGS = {
    "label_ids": ("labelIds", "labels"),
    "add_label_ids": ("addLabelIds", "add_labels"),
    "remove_label_ids": ("removeLabelIds", "remove_labels"),
}


class WorkItemValidationError(ToolException):
    """``workItemCreate`` returned errors.

    Most are validation or permission errors that repeat on the same input. The list can also hold a spam-check
    throttle, or an error from a callback after GitLab saved the item.
    """


class ResolvedParent(NamedTuple):
    type: Literal["group", "project"]
    full_path: str


class ResolvedWorkItem(NamedTuple):
    parent: ResolvedParent
    full_path: Optional[str] = None
    work_item_iid: Optional[int] = None
    id: Optional[str] = None
    full_data: Optional[dict] = None


class HealthStatus(str, Enum):
    ON_TRACK = "onTrack"
    NEEDS_ATTENTION = "needsAttention"
    AT_RISK = "atRisk"


DateString = Annotated[str, StringConstraints(pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")]


# Mapping from work item type to licensed feature enum value for tier checks.
# Values must match GitlabSubscriptions::LicensedFeatureEnum GraphQL enum.
_TYPE_TO_FEATURE = {
    "EPIC": "EPICS",
    "OBJECTIVE": "OKRS",
    "KEY_RESULT": "OKRS",
}


def _created_message(created: dict) -> str:
    """The success message, with the URL that links to the new work item from anywhere.

    A bare ``#iid`` links to the project the user is viewing, so a work item created in another project gets the wrong
    link unless the answer uses the URL.
    """
    message = f"Work item '{created.get('title')}' created successfully."
    if url := created.get("webUrl"):
        message += (
            f" Link to it with {url}, not a bare #{created.get('iid')}, "
            "which links to the current project."
        )
    return message


class WorkItemBaseTool(DuoBaseTool):
    _GET_WORK_ITEM_QUERIES = {
        "group": (GET_GROUP_WORK_ITEM_QUERY, "namespace"),
        "project": (GET_PROJECT_WORK_ITEM_QUERY, "project"),
    }

    _GET_WORK_ITEM_NOTES_QUERIES = {
        "group": (GET_GROUP_WORK_ITEM_NOTES_QUERY, "namespace"),
        "project": (GET_PROJECT_WORK_ITEM_NOTES_QUERY, "project"),
    }

    _LIST_WORK_ITEMS_QUERIES = {
        "group": (LIST_GROUP_WORK_ITEMS_QUERY, "namespace"),
        "project": (LIST_PROJECT_WORK_ITEMS_QUERY, "project"),
    }

    _GET_LABELS_QUERIES = {
        "group": (GET_GROUP_LABELS_QUERY, "group"),
        "project": (GET_PROJECT_LABELS_QUERY, "project"),
    }

    async def _validate_parent_url(
        self,
        url: Optional[str],
        group_id: Optional[Union[int, str]],
        project_id: Optional[Union[int, str]],
    ) -> ResolvedParent:
        """Resolve parent information (group or project) from URL or IDs."""
        if url:
            return self._parse_parent_work_item_url(url)
        if group_id:
            return await self._resolve_parent_path(
                parent_type="group", identifier=group_id
            )
        if project_id:
            return await self._resolve_parent_path(
                parent_type="project", identifier=project_id
            )

        raise ToolException("Must provide either URL, group_id, or project_id")

    async def _validate_work_item_url(
        self,
        url: Optional[str],
        group_id: Optional[Union[int, str]],
        project_id: Optional[Union[int, str]],
        work_item_iid: Optional[int],
    ) -> ResolvedWorkItem:
        """Resolve work item information from URL or IDs."""
        if not work_item_iid and not url:
            raise ToolException("Must provide work_item_iid if no URL is given")

        if url:
            return self._parse_work_item_url(url)

        parent = await self._validate_parent_url(
            url=None, group_id=group_id, project_id=project_id
        )

        return ResolvedWorkItem(parent=parent, work_item_iid=work_item_iid)

    async def _resolve_parent_path(
        self,
        parent_type: Literal["group", "project"],
        identifier: Union[int, str],
    ) -> ResolvedParent:
        full_path = await resolve_identifier_to_path(
            self.gitlab_client, str(identifier), parent_type
        )
        return ResolvedParent(type=parent_type, full_path=full_path)

    @staticmethod
    def _decode_path(path: str) -> str:
        """Make sure the path is safe for GraphQL (i.e., decoded slashes)."""
        return urllib.parse.unquote(path)

    def _parse_parent_work_item_url(self, url: str) -> ResolvedParent:
        """Parse parent work item (by group or project) from URL."""
        try:
            parent_type = GitLabUrlParser.detect_parent_type(
                url, relative_url_root=self.gitlab_relative_url_root
            )

            parser_map = {
                "group": GitLabUrlParser.parse_group_url,
                "project": GitLabUrlParser.parse_project_url,
            }

            parsed_url = parser_map.get(parent_type)
            if not parsed_url:
                raise ToolException(f"Unknown parent type: {parent_type}")

            path = parsed_url(
                url,
                self.gitlab_host,
                relative_url_root=self.gitlab_relative_url_root,
            )
            return ResolvedParent(type=parent_type, full_path=self._decode_path(path))
        except GitLabUrlParseError as e:
            raise ToolException(f"Failed to parse parent work item URL: {e}")

    def _parse_work_item_url(self, url: str) -> ResolvedWorkItem:
        """Parse work item from URL."""
        try:
            work_item = GitLabUrlParser.parse_work_item_url(
                url, self.gitlab_host, relative_url_root=self.gitlab_relative_url_root
            )

            return ResolvedWorkItem(
                parent=ResolvedParent(
                    type=work_item.parent_type,
                    full_path=self._decode_path(work_item.full_path),
                ),
                work_item_iid=work_item.work_item_iid,
            )
        except GitLabUrlParseError as e:
            raise ToolException(f"Failed to parse work item URL: {e}")

    async def _resolve_label_names(
        self, parent: ResolvedParent, kwargs: Dict[str, Any]
    ) -> List[str]:
        """Replaces label names in kwargs with global IDs, returning a warning per unknown name."""
        names_by_arg = {
            id_arg: list(dict.fromkeys(kwargs.pop(name_arg, None) or []))
            for id_arg, (_, name_arg) in LABEL_ARGS.items()
        }
        unique_names = list(dict.fromkeys(chain.from_iterable(names_by_arg.values())))
        if not unique_names:
            return []

        if not supports_labels_by_name():
            return [
                "Labels could not be set by name: that requires GitLab 19.4 or later "
                f"and this instance reports {get_gitlab_version()}. Pass label IDs instead."
            ]

        results = await asyncio.gather(
            *(self._resolve_label_id(parent, name) for name in unique_names)
        )
        label_ids = {name: label_id for name, label_id, _ in results}

        for id_arg, names in names_by_arg.items():
            resolved = [label_ids[name] for name in names if label_ids.get(name)]
            if resolved:
                kwargs[id_arg] = list(kwargs.get(id_arg) or []) + resolved

        return list(dict.fromkeys(warning for _, _, warning in results if warning))

    async def _resolve_label_id(
        self, parent: ResolvedParent, name: str
    ) -> Tuple[str, Optional[str], Optional[str]]:
        """Returns the name with either its global ID or a warning listing similar labels."""
        exact = await self._query_labels(parent, name)
        if exact is None:
            return name, None, self._unreadable_labels_warning(parent)

        if exact:
            # A group and its ancestors share the GroupLabel scope.
            own_scope = f"gid://gitlab/{parent.type.capitalize()}Label/"
            own = [m for m in exact if m["id"].startswith(own_scope)]
            if len(own) > 1:
                own = (
                    await self._query_labels(parent, name, include_ancestors=False)
                    or []
                )
            return name, (own or exact)[0]["id"], None

        similar = await self._query_labels(parent, name, with_similar=True)
        if similar is None:
            return name, None, self._unreadable_labels_warning(parent)

        hint = (
            f"Similar labels: {', '.join(repr(m['title']) for m in similar[:10])}."
            if similar
            else "Ask the user which existing label to use."
        )
        return (
            name,
            None,
            f"Label '{name}' was not applied: it does not exist in "
            f"{parent.type} '{parent.full_path}'. {hint}",
        )

    async def _query_labels(
        self,
        parent: ResolvedParent,
        name: str,
        with_similar: bool = False,
        include_ancestors: bool = True,
    ) -> Optional[List[Dict[str, str]]]:
        """Returns the matching labels, or None when they could not be read at all."""
        query, root_key = self._GET_LABELS_QUERIES[parent.type]
        variables = {
            "fullPath": parent.full_path,
            "name": name,
            "withSimilar": with_similar,
            "includeAncestors": include_ancestors,
        }

        try:
            response = await self.gitlab_client.graphql(query, variables)
        except Exception as error:  # pylint: disable=broad-except
            # A failed lookup must not cost the rest of the create or update.
            log.warning(
                "Label lookup failed",
                label=name,
                parent=parent.full_path,
                error=str(error),
            )
            return None

        root = (response or {}).get(root_key) or {}
        return (root.get("similar" if with_similar else "exact") or {}).get("nodes")

    @staticmethod
    def _unreadable_labels_warning(parent: ResolvedParent) -> str:
        """One systemic cause, so it is reported once rather than per label name."""
        return (
            f"Labels were not applied by name: the labels of {parent.type} "
            f"'{parent.full_path}' could not be read. Pass label IDs instead, "
            "or ask the user which label to use."
        )

    async def _resolve_work_item_type_id(self, full_path: str, type_name: str) -> str:
        """Returns type ID or raises ToolException."""
        response = await self.gitlab_client.graphql(
            GET_WORK_ITEM_TYPE_BY_NAME_QUERY, {"fullPath": full_path}
        )

        if "errors" in response:
            raise ToolException(f"GraphQL errors: {json.dumps(response['errors'])}")

        types = response.get("namespace", {}).get("workItemTypes", {}).get("nodes", [])
        match = next((t for t in types if t["name"] == type_name), None)

        if not match:
            available = [t["name"] for t in types]
            raise ToolException(
                f"Work item type '{type_name}' not found. Available types: {', '.join(available)}"
            )

        return match["id"]

    @staticmethod
    def _build_work_item_input_fields(
        kwargs: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], List[str]]:
        input_data = {}
        type_name = kwargs.get("type_name")

        if type_name in ["Issue", "Epic"]:
            start_and_due = {}

            for key in ["start_date", "due_date", "is_fixed"]:
                value = kwargs.get(key)
                if value is not None:
                    graphql_key = "".join(
                        part.capitalize() if i > 0 else part
                        for i, part in enumerate(key.split("_"))
                    )
                    start_and_due[graphql_key] = value

            if start_and_due:
                input_data["startAndDueDateWidget"] = start_and_due

        if kwargs.get("title") is not None:
            input_data["title"] = kwargs["title"]

        if kwargs.get("description") is not None:
            input_data["descriptionWidget"] = {"description": kwargs["description"]}

        if kwargs.get("health_status") is not None and type_name in ["Issue", "Epic"]:
            input_data["healthStatusWidget"] = {"healthStatus": kwargs["health_status"]}

        if kwargs.get("confidential") is not None:
            input_data["confidential"] = kwargs["confidential"]

        warnings: List[str] = []

        weight_widget = WorkItemBaseTool._build_weight_widget(kwargs, warnings)

        if weight_widget is not None:
            input_data["weightWidget"] = weight_widget

        assignees_widget = WorkItemBaseTool._build_assignees_widget(kwargs, warnings)

        if assignees_widget:
            input_data["assigneesWidget"] = assignees_widget

        labels_widget = WorkItemBaseTool._build_labels_widget(kwargs, warnings)

        if labels_widget:
            input_data["labelsWidget"] = labels_widget

        hierarchy_widget = WorkItemBaseTool._build_hierarchy_widget(kwargs, warnings)

        if hierarchy_widget:
            input_data["hierarchyWidget"] = hierarchy_widget

        linked_items_widget = WorkItemBaseTool._build_linked_items_widget(
            kwargs, warnings
        )

        if linked_items_widget:
            input_data["linkedItemsWidget"] = linked_items_widget

        todo_widget = WorkItemBaseTool._build_todo_widget(kwargs, warnings)

        if todo_widget:
            input_data["currentUserTodosWidget"] = todo_widget

        status_widget = WorkItemBaseTool._build_status_widget(kwargs, warnings)

        if status_widget:
            input_data["statusWidget"] = status_widget

        agent_plan_widget = WorkItemBaseTool._build_agent_plan_widget(kwargs)

        if agent_plan_widget:
            input_data["agentPlanWidget"] = agent_plan_widget

        return input_data, warnings

    @staticmethod
    def _build_agent_plan_widget(kwargs: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Build agentPlanWidget input from the plan content and/or its readiness fields.

        The three fields are independent inputs to the same widget: a
        plan-drafting flow writes `content`, while a scoring flow writes only
        `readinessScore` and `readinessScoreFeedback` against a plan it did
        not author. Sending an absent field as `null` would clear it, so each
        key is included only when supplied.

        The fields are also gated independently by GitLab version: the widget
        type and its `content` field exist from 19.0, while the readiness
        fields were only added to the widget input in 19.4. On a 19.0-19.3
        instance `content` goes out without the readiness fields; before 19.0
        none does, because sending an unknown argument fails the mutation with
        a schema error.

        Args:
            kwargs: Input parameters that may contain `agent_plan`,
                `readiness_score` and/or `readiness_score_feedback`.

        Returns:
            Dictionary with the agentPlanWidget input, or `None` when no
            field was supplied or none survived the version gates.
        """
        widget: Dict[str, Any] = {}
        readiness_supported = supports_agent_plan_readiness()

        if kwargs.get("agent_plan") is not None and supports_agent_plan_widget():
            widget["content"] = kwargs["agent_plan"]

        if kwargs.get("readiness_score") is not None and readiness_supported:
            widget["readinessScore"] = kwargs["readiness_score"]

        feedback = kwargs.get("readiness_score_feedback")
        if feedback is not None and readiness_supported:
            widget["readinessScoreFeedback"] = feedback

        return widget or None

    @staticmethod
    def _build_weight_widget(
        kwargs: Dict[str, Any], warnings: List[str]
    ) -> Optional[Dict[str, Any]]:
        """Build weightWidget input for work item create/update.

        Args:
            kwargs: Input parameters that may contain `weight` and/or
                `clear_weight`.
            warnings: List to collect validation warnings.

        Returns:
            Dictionary with `{"weight": <int|None>}` or `None` if neither
            `weight` nor `clear_weight` is provided. `clear_weight=True`
            sends `null` to clear the value and takes precedence over
            `weight`.
        """
        clear_weight = kwargs.get("clear_weight")
        weight = kwargs.get("weight")

        if clear_weight:
            if weight is not None:
                warnings.append(
                    "Both 'weight' and 'clear_weight=True' were provided; "
                    "clearing the weight and ignoring 'weight'."
                )
            return {"weight": None}

        if weight is None:
            return None

        if not isinstance(weight, int) or isinstance(weight, bool):
            warnings.append(
                f"Invalid weight value: {weight!r}. Must be a non-negative integer."
            )
            return None

        if weight < 0:
            warnings.append(
                f"Invalid weight value: {weight}. Must be a non-negative integer."
            )
            return None

        return {"weight": weight}

    @staticmethod
    def _build_assignees_widget(
        kwargs: Dict[str, Any], warnings: List[str]
    ) -> Optional[Dict[str, Any]]:
        """Build assignees widget configuration for work item operations.

        Args:
            kwargs: Input parameters that may contain assignee_ids
            warnings: List to collect validation warnings

        Returns:
            Dictionary with assignees widget configuration or None if not provided
        """
        if kwargs.get("assignee_ids") is None:
            return None

        valid_ids, invalid_ids = WorkItemBaseTool._normalize_gids(
            kwargs["assignee_ids"], "User"
        )

        if invalid_ids:
            warnings.append(
                f"Some assignee_ids were invalid and skipped: {invalid_ids}"
            )

        if valid_ids:
            return {"assigneeIds": valid_ids}

        return None

    @staticmethod
    def _build_labels_widget(
        kwargs: Dict[str, Any], warnings: List[str]
    ) -> Optional[Dict[str, Any]]:
        widget = {}

        for id_arg, (graphql_key, name_arg) in LABEL_ARGS.items():
            if not kwargs.get(id_arg):
                continue

            valid, invalid = WorkItemBaseTool._normalize_gids(kwargs[id_arg], "Label")
            if valid:
                widget[graphql_key] = valid
            if invalid:
                warnings.append(
                    f"{id_arg} accepts numeric IDs or 'gid://gitlab/Label/<id>', "
                    f"so {invalid} was skipped. Pass label names in '{name_arg}' instead."
                )

        return widget

    @staticmethod
    def _build_hierarchy_widget(
        kwargs: Dict[str, Any], warnings: List[str]
    ) -> Optional[Dict[str, Any]]:
        """Build hierarchy widget configuration for work item operations.

        Args:
            kwargs: Input parameters that may contain hierarchy_widget
            warnings: List to collect validation warnings

        Returns:
            Dictionary with hierarchy widget configuration or None if not provided
        """
        hierarchy_widget = kwargs.get("hierarchy_widget")

        if not hierarchy_widget:
            return None

        if not isinstance(hierarchy_widget, dict):
            warnings.append("hierarchy_widget must be a dictionary")
            return None

        parent_id = hierarchy_widget.get("parent_id")
        if not parent_id:
            warnings.append("hierarchy_widget must contain 'parent_id' key")
            return None

        # Validate and normalize the parent_id to proper GitLab GID format
        if not re.match(r"^gid://gitlab/WorkItem/\d+$", parent_id):
            warnings.append(
                f"Invalid parent_id format: {parent_id}. Expected GitLab GID."
            )
            return None

        return {"parentId": parent_id}  # Note: GraphQL expects camelCase

    @staticmethod
    def _build_linked_items_widget(
        kwargs: Dict[str, Any], warnings: List[str]
    ) -> Optional[Dict[str, Any]]:
        """Build the linkedItemsWidget input of workItemCreate.

        workItemUpdate has no input for this widget. workItemAddLinkedItems
        adds links to an existing item, but it does not accept the
        ai_workflows token scope. So a flow can link an item only when it
        creates it.

        GitLab writes the links in a callback after the save. When the
        caller cannot set work item metadata, the callback writes nothing and
        the mutation still succeeds, so a caller that relies on a link must
        read it back.

        Args:
            kwargs: Input parameters that may contain linked_items_widget
            warnings: List to collect validation warnings

        Returns:
            Dictionary with the linkedItemsWidget input, or None when no
            valid link was supplied.
        """
        widget = kwargs.get("linked_items_widget")

        if not widget:
            return None

        if not isinstance(widget, dict):
            warnings.append("linked_items_widget must be a dictionary")
            return None

        link_type = widget.get("link_type") or "RELATED"
        ids = widget.get("work_items_ids") or []
        invalid = [
            gid
            for gid in ids
            if not (
                isinstance(gid, str)
                and re.fullmatch(r"gid://gitlab/WorkItem/[0-9]+", gid)
            )
        ]

        problem = None
        if link_type not in _LINKED_ITEMS_LINK_TYPES:
            problem = (
                f"Invalid link_type: {link_type}. Expected one of "
                f"{', '.join(sorted(_LINKED_ITEMS_LINK_TYPES))}."
            )
        elif invalid:
            problem = (
                f"Invalid work_items_ids: {invalid}. Expected GitLab GIDs. "
                "No link was created."
            )
        elif not ids:
            problem = "linked_items_widget must contain 'work_items_ids'"
        elif len(ids) > LINKED_ITEMS_MAX_IDS:
            problem = (
                f"linked_items_widget takes at most {LINKED_ITEMS_MAX_IDS} "
                "work_items_ids. No link was created."
            )

        if problem:
            warnings.append(problem)
            return None

        return {"linkType": link_type, "workItemsIds": list(ids)}

    @staticmethod
    def _build_todo_widget(
        kwargs: Dict[str, Any], warnings: List[str]
    ) -> Optional[Dict[str, Any]]:
        """Build currentUserTodosWidget input for work item to-do management.

        Args:
            kwargs: Input parameters that may contain todo_action and todo_id.
            warnings: List to collect validation warnings.

        Returns:
            Dictionary with to-do widget configuration or None if not provided.
        """
        todo_action = kwargs.get("todo_action")
        if todo_action is None:
            return None

        action_key = (
            todo_action.value if isinstance(todo_action, Enum) else str(todo_action)
        )
        action_value = TODO_ACTION_MAPPING.get(action_key)
        if not action_value:
            warnings.append(
                f"Invalid todo_action '{todo_action}'. Must be 'add' or 'mark_as_done'."
            )
            return None

        widget: Dict[str, Any] = {"action": action_value}

        todo_id = kwargs.get("todo_id")
        if todo_id:
            if action_value != TODO_ACTION_MAPPING["mark_as_done"]:
                warnings.append(
                    "todo_id is only applicable when todo_action is 'mark_as_done'."
                )
            elif not re.match(r"^gid://gitlab/Todo/\d+$", str(todo_id)):
                warnings.append(
                    f"Invalid todo_id format: '{todo_id}'. Expected 'gid://gitlab/Todo/<id>'."
                )
            else:
                widget["todoId"] = todo_id

        return widget

    @staticmethod
    def _build_status_widget(
        kwargs: Dict[str, Any], warnings: List[str]
    ) -> Optional[Dict[str, Any]]:
        """Build statusWidget input for work item create/update.

        Args:
            kwargs: Input parameters that may contain `status_id`.
            warnings: List to collect validation warnings.

        Returns:
            Dictionary with `{"status": <gid>}` or `None` if `status_id` is
            not provided. `status_id` must be the global ID of an existing
            status, which can be looked up with the `get_work_item_statuses`
            tool.
        """
        status_id = kwargs.get("status_id")
        if not status_id:
            return None

        if not str(status_id).startswith("gid://gitlab/"):
            warnings.append(
                f"Invalid status_id: '{status_id}' is not a global ID "
                "(e.g. 'gid://gitlab/WorkItems::Statuses::SystemDefined::Status/1'). "
                "Look up the valid status global IDs for this namespace before "
                "retrying the update."
            )
            return None

        return {"status": status_id}

    @staticmethod
    def _normalize_gids(ids: list[Any], gid_type: str) -> tuple[list[str], list[Any]]:
        """Return (valid GIDs, invalid entries) for given user or label IDs."""
        valid = []
        invalid = []

        prefix = f"gid://gitlab/{gid_type}/"

        for value in ids:
            if not value:
                continue
            if isinstance(value, str) and value.startswith("gid://"):
                valid.append(value)
            elif isinstance(value, (int, str)) and str(value).isdigit():
                valid.append(f"{prefix}{value}")
            else:
                invalid.append(value)

        return valid, invalid

    async def _resolve_work_item_data(
        self,
        *,
        url: Optional[str],
        group_id: Optional[str],
        project_id: Optional[str],
        work_item_iid: Optional[int],
    ) -> ResolvedWorkItem:
        resolved = await self._validate_work_item_url(
            url=url,
            group_id=group_id,
            project_id=project_id,
            work_item_iid=work_item_iid,
        )

        return await self._fetch_work_item_data(resolved)

    async def _fetch_work_item_data(
        self, resolved: ResolvedWorkItem
    ) -> ResolvedWorkItem:
        base_query = (
            GET_GROUP_WORK_ITEM_QUERY
            if resolved.parent.type == "group"
            else GET_PROJECT_WORK_ITEM_QUERY
        )
        query = get_query_with_agent_plan_widget(base_query)

        variables = {
            "fullPath": resolved.parent.full_path,
            "iid": str(resolved.work_item_iid),
            **get_query_variables_for_version(
                "includeHierarchyWidget",
                "includeDevelopmentWidget",
            ),
        }

        response = await self.gitlab_client.graphql(query, variables)
        if not isinstance(response, dict):
            raise ToolException("GraphQL query returned no response or invalid format")

        root_key = "namespace" if resolved.parent.type == "group" else "project"

        if root_key not in response:
            raise ToolException(f"No {root_key} found in response")

        work_items = response.get(root_key, {}).get("workItems", {}).get("nodes", [])
        work_item = work_items[0] if work_items else None

        if not work_item:
            raise ToolException(f"Work item {resolved.work_item_iid} not found")

        work_item_id = work_item.get("id")
        if not work_item_id:
            raise ToolException("Could not find work item ID")

        return ResolvedWorkItem(
            id=work_item_id,
            full_data=work_item,
            parent=resolved.parent,
            work_item_iid=resolved.work_item_iid,
        )

    async def _create_work_item(self, resolved, type_name: str, kwargs: dict) -> str:
        if resolved.type == "project" and type_name in GROUP_ONLY_TYPES:
            raise ToolException(
                f"Work item type '{type_name}' cannot be created in a project – only in groups."
            )

        label_warnings = await self._resolve_label_names(resolved, kwargs)

        namespace_path = resolved.full_path
        type_id = await self._resolve_work_item_type_id(namespace_path, type_name)

        input_fields, warnings = self._build_work_item_input_fields(kwargs)
        warnings += label_warnings
        variables = {
            "input": {
                "namespacePath": namespace_path,
                "workItemTypeId": type_id,
                **input_fields,
            },
        }

        response = await self.gitlab_client.graphql(
            get_query_with_agent_plan_widget(CREATE_WORK_ITEM_MUTATION), variables
        )

        if "errors" in response:
            raise ToolException(f"GraphQL errors: {json.dumps(response['errors'])}")

        # GitLab can send "workItem": null.
        created = response.get("workItemCreate", {}).get("workItem") or {}
        errors = response.get("workItemCreate", {}).get("errors", [])

        if errors or not created.get("id"):
            error_class = WorkItemValidationError if errors else ToolException
            raise error_class(
                f"Failed to create work item. GraphQL errors: {response.get('errors')}, "
                f"Work item errors: {errors}"
            )

        result = {
            "message": _created_message(created),
            "work_item": created,
        }
        if warnings:
            result["warnings"] = warnings
        return json.dumps(result)

    async def _update_work_item(self, resolved, kwargs: dict) -> str:
        work_item_id = resolved.id

        label_warnings = await self._resolve_label_names(resolved.parent, kwargs)

        if not kwargs.get("type_name"):
            kwargs["type_name"] = (
                (resolved.full_data or {}).get("workItemType", {}).get("name", "")
            )

        input_fields, warnings = self._build_work_item_input_fields(kwargs)
        warnings += label_warnings

        state = kwargs.get("state")
        if state in STATE_EVENT_MAPPING:
            input_fields["stateEvent"] = STATE_EVENT_MAPPING[state]

        variables = {
            "input": {
                "id": work_item_id,
                **input_fields,
            },
        }

        response = await self.gitlab_client.graphql(
            get_query_with_agent_plan_widget(UPDATE_WORK_ITEM_MUTATION), variables
        )

        if "errors" in response:
            raise ToolException(f"GraphQL errors: {json.dumps(response['errors'])}")

        update = response.get("workItemUpdate", {})
        errors = update.get("errors", [])
        updated = update.get("workItem")

        if errors or not updated:
            raise ToolException(
                f"Failed to update work item. Work item errors: {errors}"
            )

        result = {"updated_work_item": updated}
        if warnings:
            result["warnings"] = warnings
        return json.dumps(result)

    async def _get_work_item_data(
        self,
        resolved: ResolvedWorkItem,
        mr_page_size: Optional[int] = None,
        mr_pagination_cursor: Optional[str] = None,
    ) -> Union[dict, None]:
        """Get work item data from resolved work item info.

        Args:
            resolved: Resolved work item information.
            mr_page_size: Number of related MRs to return per page (1–100).
                Defaults to None (server default).
            mr_pagination_cursor: Cursor for paginating related MRs.
                Use `endCursor` from the DEVELOPMENT widget's
                `relatedMergeRequests.pageInfo` in a previous response.

        Returns:
            Work item dict or None if not found.
        """
        base_query, root_key = self._GET_WORK_ITEM_QUERIES[resolved.parent.type]
        query = get_query_with_agent_plan_widget(base_query)

        query_variables: Dict[str, Any] = {
            "fullPath": resolved.parent.full_path,
            "iid": str(resolved.work_item_iid),
            **get_query_variables_for_version(
                "includeHierarchyWidget", "includeDevelopmentWidget"
            ),
        }

        if mr_page_size is not None:
            query_variables["mrPageSize"] = mr_page_size
        if mr_pagination_cursor is not None:
            query_variables["mrEndCursor"] = mr_pagination_cursor

        response = await self.gitlab_client.graphql(query, query_variables)

        if not isinstance(response, dict) or not response.get(root_key):
            raise ToolException(
                f"{resolved.parent.type.capitalize()} "
                f"'{resolved.parent.full_path}' not found or not accessible. "
                "Verify the full namespace path and that the workflow user "
                "has access to it."
            )

        work_items = response.get(root_key, {}).get("workItems", {}).get("nodes", [])

        return work_items[0] if work_items else None

    @override
    def _get_required_feature_for_tier_check(
        self, kwargs: Dict[str, Any]
    ) -> Optional[str]:
        """Return the feature name if all requested types map to a single licensed feature."""
        types = kwargs.get("types")
        if not types:
            type_name = kwargs.get("type_name")
            types = [type_name] if type_name else None
        if not types:
            return None

        normalized = {t.upper().replace(" ", "_") for t in types}
        features = {_TYPE_TO_FEATURE[t] for t in normalized if t in _TYPE_TO_FEATURE}

        if len(features) == 1:
            return features.pop()

        return None
