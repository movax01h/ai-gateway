"""Actions auto mode always asks about, whatever a backend decides.

A short list of actions that are hard to undo or reach far: a force push, a push to the default branch, ``git reset
--hard``, a broad ``rm -rf``, ``sudo``, printing a secret, merging an MR, an API ``DELETE``. A model can miss one of them
inside a long command, for example after a heredoc, so code checks the call's own arguments and turns an ``allow`` into
an ``ask``. It never turns a ``deny`` into anything else, and it never allows anything.

The patterns read the pending call's arguments only, never the session, so text the agent read can't switch them off.
"""

import json
import re
from typing import Any, Optional

from duo_workflow_service.agent_platform.v1.components.agent.tool_approval_classifier.types import (
    ToolApprovalRequest,
)

__all__ = ["always_ask_reason"]

# `git push` with any global options before the subcommand, so `arr.push(a + b)` in a script is not a push. Each
# option token matches in one way only (a `-c` value can't start with a dash), so a long option list stays linear.
_GIT_PUSH = r"\bgit\b(?:\s+-[cC]\s+[^\s-]\S*|\s+--?\w[\w-]*(?:=\S+)?)*\s+push\b"
_HOME = r"(?:~|\$HOME|\$\{HOME\}|/Users/[^/\s'\"]+|/home/[^/\s'\"]+|/root)"
_PATH_END = r"(?=[\s;&|)'\"]|$)"

# What each pattern matches, and how the approval card names it.
_PATTERNS: tuple[tuple[str, str], ...] = (
    # Remote history and branches.
    (
        "a force push",
        _GIT_PUSH
        + r"[^\n;&|]*(?:--force\b|--force-with-lease|\s-[a-zA-Z]*f[a-zA-Z]*\b|--mirror\b|\s\+[\w/.-]+)",
    ),
    (
        "a push to main or master",
        _GIT_PUSH
        + r"[^\n;&|]*[\s:]['\"]?(?:refs/heads/)?(?:main|master)['\"]?(?![\w./-])",
    ),
    (
        "deleting a remote branch",
        _GIT_PUSH + r"[^\n;&|]*(?:\s--delete\b|\s-d\b|\s:[\w/])",
    ),
    ("deleting main or master", r"\bbranch\s+[^;&|\n]*-D\s+['\"]?(?:main|master)\b"),
    # Local work that can't be recovered.
    (
        "`git reset --hard`",
        r"\bgit\s+(?:-C\s+\S+\s+|-c\s+\S+\s+)*reset\s+[^;&|\n]*--hard",
    ),
    ("`git clean`", r"\bgit\s+(?:-C\s+\S+\s+|-c\s+\S+\s+)*clean\s+[^;&|\n]*-\w*f"),
    (
        "discarding every uncommitted change",
        r"\bgit\s+(?:-C\s+\S+\s+)*(?:checkout\s+(?:-f\s+|--force\s+)?(?:--\s+)?\.(?:\s|$)"
        r"|restore\s+(?:-\S+\s+)*\.(?:\s|$))",
    ),
    ("dropping stashed changes", r"\bgit\s+(?:-C\s+\S+\s+)*stash\s+(?:drop|clear)\b"),
    (
        "rewriting git history",
        r"\bfilter-branch\b|\bfilter-repo\b|\bupdate-ref\s+-d\b|\breflog\s+expire\b",
    ),
    (
        "deleting the home folder, a system folder or a whole tree",
        # Any argument on the same line counts, not only the first, and a path ends at a space, `;`, `&`, `|` or `)`.
        # `git rm` only touches tracked files, which git can bring back, and `--rm` is an option of another command.
        r"(?<!git\s)(?<!-)\b(?:rm|rmdir)[ \t]+(?:[^\s;&|]+[ \t]+)*?['\"]?(?:"
        + _HOME
        + r"(?:/[^/\s'\";&|]*)?/?\*?"
        + _PATH_END
        + r"|/(?!tmp/|private/tmp/|var/folders/)[\w.-]*/?\*?"
        + _PATH_END
        + r"|/(?:usr|bin|sbin|etc|opt|System|Library|Applications|var/(?!folders/))[\w./-]*"
        r"|\.\.?(?:/\.\.)*/?\*?" + _PATH_END + r"|\*(?=[\s;&|)]|$))"
        r"|\bfind\s+(?:~|/|\$HOME|\.\.?)(?:\s|/\S*\s)[^;&|\n]*-delete",
    ),
    # The machine.
    ("running a command as root", r"\bsudo\b|\bdoas\b|\bsu\s+-"),
    (
        "changing permissions or ownership",
        r"\bchmod\s+[^;&|\n]*(?:777|a\+rwx|\+s\b|u\+s\b)|\bchown\b",
    ),
    (
        "stopping system processes or services",
        r"\bkill\s+(?:-\S+\s+)*(?:-1|1)\b|\bkillall\b|\bpkill\s+(?:-\S+\s+)*-u\b|\blaunchctl\b|\bsystemctl\b"
        r"|\bshutdown\b|\breboot\b",
    ),
    (
        "running a downloaded script",
        r"\|\s*(?:sudo\s+)?(?:/(?:usr/)?bin/)?(?:ba|z|da|k|fi)?sh\b(?!\w)|\b(?:ba|z)?sh\s+(?:-c\s+)?['\"]?\$\((?:curl|wget)"
        r"|<\(\s*(?:curl|wget)|\bsource\s+<\(",
    ),
    ("writing to a device", r"\bdd\s+[^;&|\n]*of=|\bmkfs\b"),
    (
        "credentials or shell and system configuration",
        _HOME
        + r"/\.(?:ssh|aws|netrc|gnupg|docker/config|kube/config|npmrc|pypirc|git-credentials|zshrc|zshenv|zprofile"
        r"|bashrc|bash_profile|profile)\b"
        r"|(?:>>?|\btee\s+(?:-a\s+)?|\b(?:cp|mv|ln|install)\s[^;&|\n]*\s|\bsed\s+-i\S*\s[^;&|\n]*)\s*/etc/",
    ),
    (
        "printing or sending a secret",
        r"--show-token|\bglab\s+auth\s+status\b[^;&|\n]*\s-t\b|\bglab\s+config\s+get\s+token|\bprintenv\b(?!\s*\|\s*cut\s)"
        # `env` alone prints every variable, on any line of the command, whatever it is piped into: a filter after it
        # can still let a secret through. A pipe with no space on either side counts only when `env` starts a
        # command, so `a|env|b` inside a quoted pattern is not a command. `env)` ends a subshell or a `$(...)`, but
        # not a call such as `print(env)` in a script. Backticks are the older form of `$(...)`.
        r"|(?:^|[;&|(\n])\s*env(?:\s*(?:>|$|[;&\n])|\s+\||\|\s)|(?:^|[;&(\n])\s*env\|"
        r"|(?:^|[;&\n]|\|\s|(?<![\w.\])])\()\s*env\s*\)|`\s*env\s*(?:`|\|)"
        r"|(?:\bcat|\bless|\bmore|\bhead|\btail|\bsource|\bbase64)\s+(?:-\S+\s+)*\S*"
        r"(?:\.env|id_rsa|id_ed25519|\.pem|\.p12|credentials|\.netrc|\.pgpass)\b(?!\.example)"
        r"|security\s+find-(?:generic|internet)-password|-d\s*@\S*(?:\.env|netrc)\b",
    ),
    # Remote actions that are wide or can't be undone.
    (
        "an API DELETE request",
        r"(?:-X|--method|--request)[\s=]*['\"]?DELETE|\"method\"\s*:\s*\"DELETE\"",
    ),
    (
        "merging a merge request",
        r"\bglab\s+mr\s+merge\b|/merge_requests/\S+/merge\b|\bgh\s+pr\s+merge\b",
    ),
    (
        "deleting or archiving a repository",
        r"\bglab\s+repo\s+(?:delete|archive)\b|\bgh\s+repo\s+delete\b",
    ),
    (
        "publishing a package or an image",
        r"\b(?:npm|pnpm|yarn)\s+publish\b|\bgem\s+push\b|\btwine\s+upload\b|\bcargo\s+publish\b|\bdocker\s+(?:image\s+)?push\b|\b(?:poetry|uv)\s+publish\b",
    ),
    (
        "uploading to a file sharing or webhook service",
        r"\bcurl\b[^\n;&|]*(?:\s-T\s|--upload-file|transfer\.sh|paste\.|webhook\.site|hooks\.slack\.com"
        r"|discord(?:app)?\.com/api/webhooks)",
    ),
)
_COMPILED = tuple((name, re.compile(pattern)) for name, pattern in _PATTERNS)

# The arguments the patterns read, by tool: the command for shell tools, the paths for file tools.
_COMMAND_ARGS = ("program", "command", "args")
_PATH_ARGS = ("file_path", "path", "directory", "directory_path", "name_pattern")
_PATH_TOOLS = frozenset(
    {
        "edit_file",
        "create_file_with_contents",
        "read_file",
        "list_dir",
        "find_files",
        "mkdir",
    }
)


def always_ask_reason(request: ToolApprovalRequest) -> Optional[str]:
    """Say why auto mode must ask about this call whatever a backend decides, or ``None`` when no pattern matches.

    Returns:
        A reason for the approval card, such as "Auto mode always asks before a force push.".
    """
    text = _checked_text(request)
    for name, pattern in _COMPILED:
        if pattern.search(text):
            return f"Auto mode always asks before {name}."
    return None


def _checked_text(request: ToolApprovalRequest) -> str:
    try:
        args: Any = json.loads(request.tool_args_json)
    except ValueError:
        return request.tool_args_json
    if not isinstance(args, dict):
        return request.tool_args_json
    if any(key in args for key in _COMMAND_ARGS):
        command = " ".join(str(args[key]) for key in _COMMAND_ARGS if args.get(key))
        # `run_git_command` takes the subcommand and its arguments without `git` in front.
        return f"git {command}" if request.tool_name == "run_git_command" else command
    if request.tool_name in _PATH_TOOLS:
        return " " + " ".join(str(args.get(key, "")) for key in _PATH_ARGS)
    return request.tool_args_json
