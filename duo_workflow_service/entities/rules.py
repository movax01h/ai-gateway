"""Rules that the executor and GitLab send as ``user_rule`` additional context items.

``context:inputs.user_rule`` stays the newline-joined text of every rule item except memory, as custom flows read it.
``context:inputs.rules`` maps each kind to its items' content, and ``rules/base/1.0.0.jinja`` renders it. Flows opt in
to ``rules`` by mapping it.

Each kind has one sender, and the kinds refresh differently. The executor sends ``agents_md`` (AGENTS.md files and
chat rules), and none on a tool approval, so the kind is set only when a request has such items and the stored entry
stays otherwise. Workhorse adds ``user_memory`` and ``project_memory`` to every request while the user has them, so
each kind is set, empty when none arrived, on every request that carries context: memory the user cleared is gone on
the next such turn. A request without any context, such as a retry, changes nothing.

To add a kind, route it in ``rule_kind`` and add a partial that ``rules/base/1.0.0.jinja`` includes.
"""

from typing import Optional

from duo_workflow_service.entities.agent_user_environment import _AGENT_SKILLS_ID
from duo_workflow_service.security.prompt_security import (
    DANGEROUS_TAGS,
    encode_dangerous_tags,
    strip_hidden_unicode_tags,
)
from duo_workflow_service.workflows.type_definitions import AdditionalContext

_USER_RULE_CATEGORY = "user_rule"
_AGENTS_MD_KIND = "agents_md"
_USER_MEMORY_KIND = "user_memory"
_PROJECT_MEMORY_KIND = "project_memory"
_MEMORY_KINDS = (_USER_MEMORY_KIND, _PROJECT_MEMORY_KIND)

# Tags that wrap rules and memory in prompts. Memory must not open or close them.
_MEMORY_TAGS = {
    **DANGEROUS_TAGS,
    **{
        tag: tag
        for tag in (
            "memory",
            "user_memory",
            "project_memory",
            "AGENTS.md",
            "additional_context",
            "gitlab-user-memory",
            "gitlab-project-memory",
        )
    },
}


def rule_kind(item: AdditionalContext) -> Optional[str]:
    """Return the kind of a rule item.

    GitLab sets ``kind`` in the metadata of memory items. Every other rule item renders as AGENTS.md, as it does
    in ``user_rule``.

    Args:
        item: An additional context item.

    Returns:
        ``user_memory``, ``project_memory`` or ``agents_md``, or ``None`` when the item is not a rule, such as the
        agent skills item.
    """
    if item.category != _USER_RULE_CATEGORY or item.id == _AGENT_SKILLS_ID:
        return None
    kind = (item.metadata or {}).get("kind")
    return kind if kind in _MEMORY_KINDS else _AGENTS_MD_KIND


def is_memory(item: AdditionalContext) -> bool:
    """Return whether the item is the session owner's user or project memory.

    Args:
        item: An additional context item.

    Returns:
        True for a ``user_rule`` item whose metadata ``kind`` is ``user_memory`` or ``project_memory``.
    """
    return rule_kind(item) in _MEMORY_KINDS


def sanitize_memory(text: str) -> str:
    """Remove hidden Unicode tags and encode the tags that wrap rules and memory in prompts.

    Args:
        text: The memory text that GitLab sent.

    Returns:
        The text, safe to render inside a memory block.
    """
    stripped = strip_hidden_unicode_tags(text)
    return str(encode_dangerous_tags(stripped, tags=_MEMORY_TAGS))


def build_rules(items: list[AdditionalContext]) -> dict[str, list[str]]:
    """Build ``context:inputs.rules`` from one request's additional context.

    Args:
        items: The request's additional context items. Items that are not rules, or have no content, are skipped.

    Returns:
        Each kind mapped to its items' content in arrival order. The memory kinds are always present, empty when no
        memory arrived; ``agents_md`` only when such items arrived. Memory is sanitized; AGENTS.md text stays as sent.
    """
    rules: dict[str, list[str]] = {kind: [] for kind in _MEMORY_KINDS}
    for item in items:
        kind = rule_kind(item)
        if kind is None or not item.content:
            continue
        content = (
            sanitize_memory(item.content) if kind in _MEMORY_KINDS else item.content
        )
        rules.setdefault(kind, []).append(content)
    return rules
