"""One REPL session per episode: a repl_server.py process with the task's library importable.

`docker` runs the server in a throwaway container with no network, a read-only root and small limits;
`local` runs it as a plain subprocess and is for trusted code only (the generator's own tests).
"""

from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCKER_IMAGE = os.environ.get("REPLSCOUT_IMAGE", "python:3.12-alpine")
STARTUP_SECONDS = 60
GRACE_SECONDS = 8


class SandboxError(RuntimeError):
    """The sandbox itself failed; never the model's code."""


class ReplSession:
    def __init__(self, library: str, source: str, backend: str = "docker", files: dict[str, str] | None = None, image: str | None = None):
        self.backend = backend
        self.dir = Path(tempfile.mkdtemp(prefix="replscout-"))
        os.chmod(self.dir, 0o755)
        (self.dir / "lib").mkdir()
        if source:
            (self.dir / "lib" / f"{library}.py").write_text(source)
        for relative, content in (files or {}).items():
            target = self.dir / "lib" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
        shutil.copy(HERE / "repl_server.py", self.dir / "repl_server.py")
        self.name = f"replscout-{uuid.uuid4().hex[:12]}"
        if backend == "docker":
            command = [
                "docker", "run", "-i", "--rm", "--name", self.name, "--network", "none",
                "--memory", "256m", "--cpus", "1", "--pids-limit", "64", "--read-only",
                "--tmpfs", "/tmp:size=16m", "--tmpfs", "/work:size=16m,mode=1777", "--user", "65534:65534",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
                "-v", f"{self.dir}:/opt/replscout:ro", "-w", "/work",
                "-e", "PYTHONPATH=/opt/replscout/lib", "-e", "PYTHONDONTWRITEBYTECODE=1", "-e", "HOME=/work",
                image or DOCKER_IMAGE, "python3", "-u", "/opt/replscout/repl_server.py",
            ]
            env = None
        elif backend == "local":
            command = ["python3", "-u", str(self.dir / "repl_server.py")]
            env = {**os.environ, "PYTHONPATH": str(self.dir / "lib"), "PYTHONDONTWRITEBYTECODE": "1"}
        else:
            raise ValueError(f"unknown sandbox backend {backend!r}")
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
            cwd=self.dir if backend == "local" else None,
        )
        ready = self._read(STARTUP_SECONDS)
        if not ready.get("ready"):
            raise SandboxError(f"REPL did not start: {ready}")

    def _read(self, timeout: float) -> dict:
        readable, _, _ = select.select([self.process.stdout], [], [], timeout)
        if not readable:
            raise SandboxError("no reply from the REPL")
        line = self.process.stdout.readline()
        if not line:
            stderr = self.process.stderr.read().decode(errors="replace")[-500:]
            raise SandboxError(f"REPL exited: {stderr}")
        return json.loads(line)

    def run(self, code: str, timeout: float = 10.0) -> tuple[str, bool]:
        """Execute code in the session. Returns (output, failed)."""
        try:
            self.process.stdin.write((json.dumps({"code": code, "timeout": timeout}) + "\n").encode())
            self.process.stdin.flush()
            reply = self._read(timeout + GRACE_SECONDS)
        except (SandboxError, BrokenPipeError, OSError):
            self.close()
            return "The REPL process died (out of memory or killed). Its state is lost.", True
        return reply["output"], bool(reply["error"])

    def close(self) -> None:
        if self.process.poll() is None:
            if self.backend == "docker":
                subprocess.run(["docker", "kill", self.name], capture_output=True)
            self.process.kill()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            try:
                stream.close()
            except OSError:
                pass
        shutil.rmtree(self.dir, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
