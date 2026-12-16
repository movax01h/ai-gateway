# AGENTS.md

This directory holds GitLab Duo's core system prompt: who Duo is and how it works, on every surface. Specialized
agents extend it through its Jinja blocks.

Keep it free of anything specific to one agent, surface, tool, or run: that belongs in the agent's own layer, its
tools, or the context of the session. Before changing it, read
[`ai/features/code/developer/config/PRINCIPLES.md`](../../../features/code/developer/config/PRINCIPLES.md).
