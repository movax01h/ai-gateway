"""Registry of prompt roots under ``ai/features/`` and ``ai/shared/``.

A feature owns its prompts in ``ai/features/<domain>/<feature>/prompts/``. A
feature with several file-based prompts lists them in
``prompts/subprompts_index.yml``. A definition that several features use lives
in ``ai/shared/<name>/prompts/``.
Both discovery paths consult this registry by prompt id:

- version-file discovery in ``LocalPromptRegistry._resolve_id``
- Jinja ``{% include %}`` resolution via ``FeatureRootLoader`` in ``base.py``

Registration strips the prompt-id prefix, so a self-namespaced include such as
``glab_ask_git_command/system/1.0.0.jinja`` keeps working unchanged.
"""

from pathlib import Path

from lib.feature_roots import feature_subdirs
from lib.subprompts_index import read_subprompts_index

__all__ = [
    "LEGACY_INCLUDE_ALIASES",
    "RETIRED_INCLUDE_NAMES",
    "discover_feature_prompts",
    "feature_prompt_root",
    "nested_prompt_roots",
    "register_prompt_root",
]

# Include names that a move retired, mapped to the current name of the file.
# Custom AI Catalog flows include by the old name, so the Flow Registry must
# keep serving it (ai-assist#3494).
LEGACY_INCLUDE_ALIASES: dict[str, str] = {
    "common/api_assistant/system/1.0.0.jinja": "slack_assistant/common/api_assistant/system/1.0.0.jinja",
    "common/branch_naming/1.0.0.jinja": "developer/common/branch_naming/1.0.0.jinja",
    "common/code_review_previous_review/1.0.0.jinja": "code_review/common/code_review_previous_review/1.0.0.jinja",
    "common/code_review_previous_review_rules/1.0.0.jinja": "code_review/common/code_review_previous_review_rules/1.0.0.jinja",
    "common/code_review_reconciliation/1.0.0.jinja": "code_review/common/code_review_reconciliation/1.0.0.jinja",
    "common/code_review_scope_handling/1.0.0.jinja": "code_review/common/code_review_scope_handling/1.0.0.jinja",
    "common/developer/system/1.0.0.jinja": "developer/common/system/1.0.0.jinja",
    "common/fix_pipeline_failure_categories/1.0.0.jinja": "fix_pipeline/common/fix_pipeline_failure_categories/1.0.0.jinja",
    "common/fix_pipeline_failure_categories/1.0.1.jinja": "fix_pipeline/common/fix_pipeline_failure_categories/1.0.1.jinja",
    "common/git_commits/1.0.0.jinja": "developer/common/git_commits/1.0.0.jinja",
    "common/merge_request_guidelines/1.0.0.jinja": "developer/common/merge_request_guidelines/1.0.0.jinja",
    "fix_pipeline_experiment/system/1.0.0.jinja": "fix_pipeline/experiment/system/1.0.0.jinja",
    "fix_pipeline_experiment/user/1.0.0.jinja": "fix_pipeline/experiment/user/1.0.0.jinja",
    "fix_pipeline_fix_types/1.0.0.jinja": "fix_pipeline/common/fix_pipeline_fix_types/1.0.0.jinja",
    "security/skillguard_scan/audit_system/1.0.0.jinja": "skill_analyzer/audit_system/1.0.0.jinja",
    "security/skillguard_scan/audit_user/1.0.0.jinja": "skill_analyzer/audit_user/1.0.0.jinja",
    "security/skillguard_scan/fact_check_system/1.0.0.jinja": "skill_analyzer/fact_check_system/1.0.0.jinja",
    "security/skillguard_scan/fact_check_user/1.0.0.jinja": "skill_analyzer/fact_check_user/1.0.0.jinja",
    "security/skillguard_scan/judge_system/1.0.0.jinja": "skill_analyzer/judge_system/1.0.0.jinja",
    "security/skillguard_scan/judge_user/1.0.0.jinja": "skill_analyzer/judge_user/1.0.0.jinja",
    "security/skillguard_scan/purpose_system/1.0.0.jinja": "skill_analyzer/purpose_system/1.0.0.jinja",
    "security/skillguard_scan/purpose_user/1.0.0.jinja": "skill_analyzer/purpose_user/1.0.0.jinja",
    "security/skillguard_scan/security_invariant/1.0.0.jinja": "skill_analyzer/security_invariant/1.0.0.jinja",
    "security/skillguard_scan/supervisor_system/1.0.0.jinja": "skill_analyzer/supervisor_system/1.0.0.jinja",
    "security/skillguard_scan/supervisor_user/1.0.0.jinja": "skill_analyzer/supervisor_user/1.0.0.jinja",
    "skillguard_scan/audit_system/1.0.0.jinja": "skill_analyzer/audit_system/1.0.0.jinja",
    "skillguard_scan/audit_user/1.0.0.jinja": "skill_analyzer/audit_user/1.0.0.jinja",
    "skillguard_scan/fact_check_system/1.0.0.jinja": "skill_analyzer/fact_check_system/1.0.0.jinja",
    "skillguard_scan/fact_check_user/1.0.0.jinja": "skill_analyzer/fact_check_user/1.0.0.jinja",
    "skillguard_scan/judge_system/1.0.0.jinja": "skill_analyzer/judge_system/1.0.0.jinja",
    "skillguard_scan/judge_user/1.0.0.jinja": "skill_analyzer/judge_user/1.0.0.jinja",
    "skillguard_scan/purpose_system/1.0.0.jinja": "skill_analyzer/purpose_system/1.0.0.jinja",
    "skillguard_scan/purpose_user/1.0.0.jinja": "skill_analyzer/purpose_user/1.0.0.jinja",
    "skillguard_scan/security_invariant/1.0.0.jinja": "skill_analyzer/security_invariant/1.0.0.jinja",
    "skillguard_scan/supervisor_system/1.0.0.jinja": "skill_analyzer/supervisor_system/1.0.0.jinja",
    "skillguard_scan/supervisor_user/1.0.0.jinja": "skill_analyzer/supervisor_user/1.0.0.jinja",
}

# Include names deleted on purpose, with no replacement. Only
# scripts/check_include_names.py reads this. Before you add a name, check that
# no AI Catalog flow includes it.
RETIRED_INCLUDE_NAMES: frozenset[str] = frozenset(
    {
        "common/project_activity_fetch_issues/1.0.0.jinja",
        "common/project_activity_fetch_merge_requests/1.0.0.jinja",
        "feature_discovery_search/system/1.0.0.jinja",
        "feature_discovery_search/user/1.0.0.jinja",
        "list_available_tools/system/1.0.0.jinja",
        "list_available_tools/user/1.0.0.jinja",
        "project_activity_create_summary_issue/system/1.0.0.jinja",
        "project_activity_create_summary_issue/user/1.0.0.jinja",
        "project_activity_fetch_issues_closed/user/1.0.0.jinja",
        "project_activity_fetch_issues_new/user/1.0.0.jinja",
        "project_activity_fetch_issues_updated/user/1.0.0.jinja",
        "project_activity_fetch_merge_requests_closed/user/1.0.0.jinja",
        "project_activity_fetch_merge_requests_new/user/1.0.0.jinja",
        "project_activity_fetch_merge_requests_updated/user/1.0.0.jinja",
        "project_activity_summarize_project_activity/system/1.0.0.jinja",
        "project_activity_summarize_project_activity/user/1.0.0.jinja",
        "recommend_reviewers_assign/system/3.0.0-dev.jinja",
        "recommend_reviewers_assign/user/3.0.0-dev.jinja",
        "review/recommend_reviewers_assign/system/3.0.0-dev.jinja",
        "review/recommend_reviewers_assign/user/3.0.0-dev.jinja",
        "review/risk_classification/system/1.0.0.jinja",
        "review/risk_classification/system/2.0.0.jinja",
        "review/risk_classification/user/1.0.0.jinja",
        "review/risk_classification/user/2.0.0.jinja",
        "review/submit_risk_classification/system/1.0.0.jinja",
        "review/submit_risk_classification/user/1.0.0.jinja",
        "risk_classification/system/1.0.0.jinja",
        "risk_classification/system/2.0.0.jinja",
        "risk_classification/user/1.0.0.jinja",
        "risk_classification/user/2.0.0.jinja",
        "submit_risk_classification/system/1.0.0.jinja",
        "submit_risk_classification/user/1.0.0.jinja",
    }
)

# prompt id -> the `prompts/` directory that owns it
_FEATURE_PROMPT_ROOTS: dict[str, Path] = {}

# feature `prompts/` directory -> the dirs its `subprompts_index.yml` lists
_NESTED_PROMPT_ROOTS: dict[Path, tuple[Path, ...]] = {}


def register_prompt_root(feature_id: str, prompts_dir: Path) -> None:
    """Register a ``prompts/`` dir under a prompt id.

    Args:
        feature_id: The prompt id, for example ``glab_ask_git_command`` or
            ``chat/react``.
        prompts_dir: The ``prompts/`` directory that owns the id.

    Raises:
        ValueError: If ``feature_id`` is already registered to a different path.
            Two directories sharing an id would resolve nondeterministically;
            raising surfaces the collision instead.
    """
    prompts_dir = Path(prompts_dir)
    existing = _FEATURE_PROMPT_ROOTS.get(feature_id)
    if existing is not None and existing != prompts_dir:
        raise ValueError(
            f"Duplicate prompt feature id {feature_id!r}: already registered at "
            f"{existing}, cannot also register {prompts_dir}"
        )
    _FEATURE_PROMPT_ROOTS[feature_id] = prompts_dir


def feature_prompt_root(feature_id: str) -> Path | None:
    """Return the registered ``prompts/`` dir for a prompt id, or ``None``."""
    return _FEATURE_PROMPT_ROOTS.get(feature_id)


def nested_prompt_roots(prompts_dir: Path) -> tuple[Path, ...]:
    """Return the dirs of the prompts that the index in ``prompts_dir`` lists.

    A file in one of these dirs resolves only under that prompt's id.

    Args:
        prompts_dir: A registered ``prompts/`` dir.

    Returns:
        The dirs that ``discover_feature_prompts`` read from the
        ``subprompts_index.yml`` in ``prompts_dir``, or an empty tuple.
    """
    return _NESTED_PROMPT_ROOTS.get(prompts_dir, ())


def discover_feature_prompts(features_dir: Path | None = None) -> None:
    """Register the ``prompts/`` dirs under ``ai/features/`` and ``ai/shared/``.

    ``ai/features/<domain>/<feature>/prompts/`` registers as ``<feature>`` and as
    ``<domain>/<feature>``, so a nested id such as ``chat/react`` keeps its name
    after it moves to ``ai/features/chat/react/``. Each prompt that the
    feature's ``prompts/subprompts_index.yml`` lists registers under its listed
    ID, and its files resolve only under that ID.
    ``ai/shared/<name>/prompts/`` registers as ``<name>``. A directory
    without ``prompts/`` (for example a flow-only feature) is skipped.
    Idempotent and silent when a tree is absent.

    Args:
        features_dir: The ``ai/features`` directory to scan. ``ai/shared`` is its
            sibling. Defaults to ``default_features_dir()`` when not provided.

    Raises:
        ValueError: If two directories register the same prompt id, or if a
            ``subprompts_index.yml`` is malformed or lists a directory without
            ``base/``.
    """
    for found in feature_subdirs("prompts", features_dir):
        register_prompt_root(found.name, found.path)
        if found.shared:
            continue
        register_prompt_root(f"{found.domain}/{found.name}", found.path)
        subprompts = read_subprompts_index(found.path)
        for prompt_id, prompt_dir in subprompts.items():
            register_prompt_root(prompt_id, prompt_dir)
        if subprompts:
            _NESTED_PROMPT_ROOTS[found.path] = tuple(subprompts.values())
