"""Run a command in a task's SWE-bench test environment, against the agent's edits.

The agents work on a host checkout that has no project environment. This gives them
the real one: each task's official `swebench/sweb.eval.*` image runs as a container
(no network), and every call copies the checkout's current diff into /testbed, on top
of the image's own state, before running the command there.

    envrun pytest astropy/io/fits/tests/test_header.py -x
    envrun "python reproduce.py"

The benchmark's own fail-to-pass tests are not in the image (SWE-bench applies them
only at evaluation), so the agent can run the existing suite and its own scripts but
not the hidden tests.

Driver side (run_claude_code): start_container() before the run, stop_container()
after it, and ENVRUN_CONTAINER / ENVRUN_REPO in the agent's environment.
Standalone on purpose: the agent's shell calls this file by path.
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

DOCKER = "docker"
TIMEOUT_S = 900
HEAD, TAIL = 2000, 12000
_BASE_TAG = "envrun-base"   # the image's own /testbed state, committed at start


def image_for(task_id: str) -> str:
    return f"swebench/sweb.eval.x86_64.{task_id.replace('__', '_1776_')}:latest"


def container_for(task_id: str, arm: str) -> str:
    safe = "".join(c if c.isalnum() or c in "_.-" else "_" for c in f"{task_id}_{arm}")
    return f"envrun_{safe}"


def _docker(*args: str, input: str | None = None, timeout: int = 120):
    return subprocess.run([DOCKER, *args], input=input, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


def start_container(task_id: str, arm: str) -> str:
    """A fresh container per run, with the image's /testbed state tagged so every
    call can return to it before applying the agent's diff."""
    name = container_for(task_id, arm)
    _docker("rm", "-f", name)
    r = _docker("run", "-d", "--name", name, "--network", "none", image_for(task_id),
                "sleep", "infinity")
    if r.returncode != 0:
        raise RuntimeError(f"envrun: cannot start {image_for(task_id)}: {r.stderr.strip()[:300]}")
    setup = ("cd /testbed && git config user.email env@local && git config user.name env "
             "&& git add -A && git commit -qm envrun-base --allow-empty --no-verify "
             f"&& git tag -f {_BASE_TAG}")
    r = _docker("exec", name, "bash", "-c", setup)
    if r.returncode != 0:
        raise RuntimeError(f"envrun: cannot snapshot /testbed: {r.stderr.strip()[:300]}")
    return name


def stop_container(name: str) -> None:
    _docker("rm", "-f", name)


def _git(repo: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")


def current_diff(repo: str) -> str:
    """The checkout's edits against its baseline commit, new files included."""
    _git(repo, "add", "-A")
    diff = _git(repo, "diff", "--cached", "--binary", "HEAD").stdout
    _git(repo, "reset", "-q")
    return diff


def sync(name: str, repo: str) -> str | None:
    """Reset /testbed to the image state and apply the current diff. Returns an
    error message if the diff does not apply, else None."""
    diff = current_diff(repo)
    with tempfile.NamedTemporaryFile("w", suffix=".diff", delete=False,
                                     encoding="utf-8", newline="\n") as f:
        f.write(diff)
        tmp = f.name
    try:
        _docker("cp", tmp, f"{name}:/tmp/agent.diff")
    finally:
        os.unlink(tmp)
    apply = (f"cd /testbed && git reset -q --hard {_BASE_TAG} && git clean -fdq && "
             "if [ -s /tmp/agent.diff ]; then git apply --whitespace=nowarn /tmp/agent.diff; fi")
    r = _docker("exec", name, "bash", "-c", apply)
    return None if r.returncode == 0 else (r.stderr or r.stdout).strip()


def run(name: str, repo: str, command: str) -> tuple[int, str]:
    err = sync(name, repo)
    if err:
        return 1, f"envrun: your current edits could not be applied in the test environment:\n{err}"
    script = ("export TERM=dumb NO_COLOR=1 PY_COLORS=0; "
              "source /opt/miniconda3/bin/activate && conda activate testbed && cd /testbed && "
              f"timeout {TIMEOUT_S} bash -c {shlex.quote(command)}")
    try:
        r = _docker("exec", name, "bash", "-c", script, timeout=TIMEOUT_S + 60)
    except subprocess.TimeoutExpired:
        return 124, f"envrun: command timed out after {TIMEOUT_S}s"
    out = (r.stdout or "") + (r.stderr or "")
    if len(out) > HEAD + TAIL:
        out = out[:HEAD] + f"\n... [{len(out) - HEAD - TAIL} characters omitted] ...\n" + out[-TAIL:]
    return r.returncode, out


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: envrun <command>   (runs in the project's test environment)")
        return 2
    name = os.environ.get("ENVRUN_CONTAINER")
    repo = os.environ.get("ENVRUN_REPO") or os.getcwd()
    if not name:
        print("envrun: no test environment is configured for this session")
        return 2
    command = argv[0] if len(argv) == 1 else shlex.join(argv)
    code, out = run(name, str(Path(repo)), command)
    sys.stdout.write(out if out.endswith("\n") or not out else out + "\n")
    sys.stdout.write(f"[exit code {code}]\n")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
