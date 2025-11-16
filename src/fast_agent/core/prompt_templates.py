"""
Helpers for applying template variables to system prompts after initial bootstrap.
"""

from __future__ import annotations

import platform
import re
from pathlib import Path
from typing import Mapping, MutableMapping


def _resolve_agent_skills(workspace_root: str | None) -> str:
    """
    Load and format agent skills from the workspace directory.

    Args:
        workspace_root: The workspace root directory to search for skills

    Returns:
        Formatted skills content for inclusion in the system prompt
    """
    if not workspace_root:
        return ""

    try:
        # Import here to avoid circular dependencies
        from fast_agent.skills.registry import SkillRegistry, format_skills_for_prompt

        # Create a registry pointed at the workspace root
        registry = SkillRegistry(base_dir=Path(workspace_root), override_directory=None)

        # Load skills from the workspace
        manifests = registry.load_manifests()

        # Format for prompt inclusion
        return format_skills_for_prompt(manifests)

    except Exception:
        # If skills loading fails for any reason, return empty string
        # This matches the behavior of {{file_silent:...}} templates
        return ""


def apply_template_variables(
    template: str | None, variables: Mapping[str, str | None] | None
) -> str | None:
    """
    Apply a mapping of template variables to the provided template string.

    This helper intentionally performs no work when either the template or variables
    are empty so callers can safely execute it during both the initial and late
    initialization passes without accidentally stripping placeholders too early.

    Supports both simple variable substitution and file template patterns:
    - {{variable}} - Simple variable replacement
    - {{file:relative/path}} - Reads file contents (relative to workspaceRoot, errors if missing)
    - {{file_silent:relative/path}} - Reads file contents (relative to workspaceRoot, empty if missing)
    - {{agentSkills}} - Loads and formats agent skills from workspaceRoot (empty if missing)
    """
    if not template or not variables:
        return template

    resolved = template

    # Get workspaceRoot for file resolution
    workspace_root = variables.get("workspaceRoot")

    # Apply {{file:...}} templates (relative paths required, resolved from workspaceRoot)
    file_pattern = re.compile(r"\{\{file:([^}]+)\}\}")

    def replace_file(match):
        file_path_str = match.group(1).strip()
        file_path = Path(file_path_str).expanduser()

        # Enforce relative paths
        if file_path.is_absolute():
            raise ValueError(
                f"File template paths must be relative, got absolute path: {file_path_str}"
            )

        # Resolve against workspaceRoot if available
        if workspace_root:
            resolved_path = (Path(workspace_root) / file_path).resolve()
        else:
            resolved_path = file_path.resolve()

        return resolved_path.read_text(encoding="utf-8")

    resolved = file_pattern.sub(replace_file, resolved)

    # Apply {{file_silent:...}} templates (missing files become empty strings)
    file_silent_pattern = re.compile(r"\{\{file_silent:([^}]+)\}\}")

    def replace_file_silent(match):
        file_path_str = match.group(1).strip()
        file_path = Path(file_path_str).expanduser()

        # Enforce relative paths
        if file_path.is_absolute():
            raise ValueError(
                f"File template paths must be relative, got absolute path: {file_path_str}"
            )

        # Resolve against workspaceRoot if available
        if workspace_root:
            resolved_path = (Path(workspace_root) / file_path).resolve()
        else:
            resolved_path = file_path.resolve()

        try:
            return resolved_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    resolved = file_silent_pattern.sub(replace_file_silent, resolved)

    # Apply {{agentSkills}} template (load from workspace)
    if "{{agentSkills}}" in resolved:
        skills_content = _resolve_agent_skills(workspace_root)
        resolved = resolved.replace("{{agentSkills}}", skills_content)

    # Apply simple variable substitutions
    for key, value in variables.items():
        if value is None:
            continue
        placeholder = f"{{{{{key}}}}}"
        if placeholder in resolved:
            resolved = resolved.replace(placeholder, value)

    return resolved


def enrich_with_environment_context(
    context: MutableMapping[str, str], cwd: str | None, client_info: Mapping[str, str] | None
) -> None:
    """
    Populate the provided context mapping with environment details used for template replacement.
    """
    if cwd:
        context["workspaceRoot"] = cwd

    server_platform = platform.platform()
    python_version = platform.python_version()

    # Provide individual placeholders for automation
    if server_platform:
        context["hostPlatform"] = server_platform
    context["pythonVer"] = python_version

    env_lines: list[str] = []
    if cwd:
        env_lines.append(f"Workspace root: {cwd}")
    if client_info:
        display_name = client_info.get("title") or client_info.get("name")
        version = client_info.get("version")
        if display_name:
            if version and version != "unknown":
                env_lines.append(f"Client: {display_name} {version}")
            else:
                env_lines.append(f"Client: {display_name}")
    if server_platform:
        env_lines.append(f"Host platform: {server_platform}")

    if env_lines:
        formatted = "Environment:\n- " + "\n- ".join(env_lines)
        context["env"] = formatted
