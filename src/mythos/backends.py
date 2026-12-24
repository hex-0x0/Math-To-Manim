"""The model backend: the Claude CLI on your subscription login.

``claude -p --model <model>`` with tools, MCP servers, slash commands and
project settings switched off, run from an empty directory. ``M2M_COMMAND``
may point at another ``claude`` executable.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable

from mythos.settings import DEFAULT_COMMAND, DEFAULT_MODEL, DEFAULT_TIMEOUT


class BackendAuthError(RuntimeError):
    """The model backend is reachable but refuses our credentials."""


#: Substrings that mark an authentication failure in CLI output.
_AUTH_MARKERS = (
    "not logged in",
    "please run /login",
    "failed to authenticate",
    "invalid authentication credentials",
    "authentication_error",
    "api error: 401",
    "http 401",
    "401 unauthorized",
)

#: Access-violation exit codes from a flaky Windows CLI, worth retrying.
_CRASH_EXIT_CODES = {3221225477, -1073741819}
_CLI_CRASH_RETRIES = 3


# --------------------------------------------------------------------- #
# Locating the CLI executable (Windows npm shims)                         #
# --------------------------------------------------------------------- #

#: Where ``npm install -g @anthropic-ai/claude-code`` puts the native binary,
#: relative to the directory holding its ``claude.cmd`` shim.
_CLAUDE_NATIVE_EXE = ("node_modules", "@anthropic-ai", "claude-code", "bin", "claude.exe")

#: Windows command-line limits. A ``.cmd``/``.bat`` shim runs through
#: cmd.exe, whose line tops out at 8191 characters; a native executable gets
#: CreateProcess's ~32k. Leave headroom for quoting.
_CMD_SHIM_LINE_LIMIT = 8191
_CREATE_PROCESS_LINE_LIMIT = 32767
_LINE_HEADROOM = 512


def _is_cmd_shim(executable: str) -> bool:
    return executable.lower().endswith((".cmd", ".bat"))


def resolve_command(
    command: str,
    *,
    which: Callable[[str], str | None] = shutil.which,
    os_name: str = os.name,
) -> str:
    """Resolve a CLI executable, tolerating Windows .cmd shims.

    On Windows the npm shim ``claude.cmd`` is what PATH finds; when the native
    ``claude.exe`` sits beside it, prefer that (it is not bound by cmd.exe's
    8191-character command line).
    """
    found = which(command)
    if not found and os_name == "nt" and not _is_cmd_shim(command):
        found = which(command + ".cmd")
    if not found:
        return command
    if os_name == "nt" and _is_cmd_shim(found) and Path(found).stem.lower() == "claude":
        native = Path(found).parent.joinpath(*_CLAUDE_NATIVE_EXE)
        if native.is_file():
            return str(native)
    return found


def command_line_limit(executable: str) -> int:
    """Longest command line the OS will hand to ``executable`` (Windows)."""
    if _is_cmd_shim(executable):
        return _CMD_SHIM_LINE_LIMIT
    return _CREATE_PROCESS_LINE_LIMIT


#: Every chain call is a pure text-in, text-out completion. Without these
#: flags ``claude -p`` loads the full agent: built-in tool definitions, the
#: user's MCP servers, plugins, skills and every CLAUDE.md up from the working
#: directory — about 35k input tokens per call, measured, against about 3k
#: with them. It also lets the model wander off into tool use.
ISOLATION_FLAGS: tuple[str, ...] = (
    "--tools", "",
    "--strict-mcp-config",
    "--disable-slash-commands",
    "--setting-sources", "local",
)


def neutral_cwd() -> str:
    """An empty working directory, so no project CLAUDE.md is picked up."""
    path = Path(tempfile.gettempdir()) / "m2m-claude-cwd"
    path.mkdir(exist_ok=True)
    return str(path)


def claude_cli_command(
    executable: str,
    *,
    model: str,
    system_extra: str | None,
    prompt: str,
    os_name: str = os.name,
    output_format: str = "text",
) -> tuple[list[str], str | None]:
    """Build the ``claude -p`` argv and decide how the prompt travels.

    Returns ``(argv, stdin_text)``. The Windows Claude CLI can crash reading
    piped stdin, so on Windows the prompt rides in argv whenever the whole
    command line fits the limit of the resolved executable; otherwise (and
    always off Windows) it goes through stdin.
    """
    cmd = [executable, "-p", "--output-format", output_format, "--model", model,
           *ISOLATION_FLAGS]
    if system_extra:
        cmd += ["--append-system-prompt", system_extra]
    if os_name != "nt":
        return cmd, prompt
    with_prompt = cmd[:2] + [prompt] + cmd[2:]
    # Each argument is quoted and space-separated on the command line.
    line_length = sum(len(arg) + 3 for arg in with_prompt)
    if line_length <= command_line_limit(executable) - _LINE_HEADROOM:
        return with_prompt, None
    return cmd, prompt


# --------------------------------------------------------------------- #
# One call, any backend                                                  #
# --------------------------------------------------------------------- #

def run_model(
    prompt: str,
    *,
    system_extra: str | None = None,
    command: str = DEFAULT_COMMAND,
    model: str = DEFAULT_MODEL,
    timeout: float = DEFAULT_TIMEOUT,
) -> str:
    """Send one prompt to the Claude CLI and return its raw text reply."""
    return _run_claude(resolve_command(command), prompt, system_extra=system_extra,
                       model=model, timeout=timeout)


def _run_claude(executable: str, prompt: str, *, system_extra: str | None,
                model: str, timeout: float) -> str:
    cmd, stdin_prompt = claude_cli_command(
        executable, model=model, system_extra=system_extra, prompt=prompt)
    # This repo runs the chain on the Claude CLI's subscription login.
    # A stray ANTHROPIC_API_KEY in the environment would silently
    # override that login (and 401 if stale), so scrub it.
    env = {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"}
    # The Windows Claude CLI intermittently dies with an access
    # violation (0xC0000005); retry those crashes a few times.
    for attempt in range(_CLI_CRASH_RETRIES + 1):
        completed = subprocess.run(
            cmd, input=stdin_prompt, text=True, capture_output=True,
            encoding="utf-8", errors="replace", env=env, cwd=neutral_cwd(),
            timeout=timeout, check=False,
        )
        if completed.returncode not in _CRASH_EXIT_CODES:
            break
        time.sleep(1.5 * (attempt + 1))
    _raise_for_failure(completed, cmd)
    stripped = (completed.stdout or "").strip().lower()
    if stripped.startswith("not logged in"):
        raise BackendAuthError(
            f"The {Path(cmd[0]).stem!r} backend is not logged in. "
            "Run `claude /login`."
        )
    return completed.stdout


def _raise_for_failure(completed: subprocess.CompletedProcess, cmd: list[str]) -> None:
    if completed.returncode == 0:
        return
    combined = f"{completed.stdout}\n{completed.stderr}".lower()
    if any(marker in combined for marker in _AUTH_MARKERS):
        raise BackendAuthError(
            f"The {Path(cmd[0]).stem!r} backend rejected our credentials.\n"
            "Run `claude /login` (the chain uses the CLI's subscription login; "
            "a stale ANTHROPIC_API_KEY is scrubbed on purpose).\n"
            f"backend output (tail):\n{combined[-1200:]}"
        )
    raise RuntimeError(
        f"Mythos model command failed (exit {completed.returncode})\n"
        f"command: {cmd[0]}\n"
        f"stdout:\n{(completed.stdout or '')[-2000:]}\n"  # Claude gives its reason here
        f"stderr:\n{(completed.stderr or '')[-4000:]}"
    )
