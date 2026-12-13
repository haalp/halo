"""One REPL session per episode: a repl_server.py process with the task's library importable.

`docker` runs the server in a throwaway container with no network, a read-only root and small limits;
`baseten` runs it in a Baseten sandbox (one per episode, deleted at the end), reached over HTTP;
`local` runs it as a plain subprocess and is for trusted code only (the generator's own tests).

The Baseten backend needs BASETEN_API_KEY. Its sandboxes are isolated from this machine but do have outbound
network unless REPLSCOUT_BASETEN_IMAGE names an image and policy that say otherwise: `docker` is the stricter one.
`python sandbox.py --sweep` deletes any sandbox this module left behind.
"""

from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import random
import resource
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import vendor

HERE = Path(__file__).resolve().parent
DOCKER_IMAGE = os.environ.get("REPLSCOUT_IMAGE", "python:3.12-alpine")
STARTUP_SECONDS = 60
GRACE_SECONDS = 8


BASETEN_API = "https://api.baseten.co/v1"
# Sandbox images of the real-package suites, and the pinned requirements that make the same environment in a
# Baseten sandbox (installed there when the sandbox starts).
REQUIREMENTS = {
    "replscout-real:1": "realpkg_requirements.txt", "replscout-realtest:1": "realtest_requirements.txt",
    "replscout-realtest2:1": "realtest2_requirements.txt",
    "replscout-realtrain:1": "realtrain_requirements.txt", "replscout-realtrain2:1": "realtrain2_requirements.txt",
    "replscout-realtrain3:1": "realtrain3_requirements.txt",
}
BASETEN_PORT = 8811
_token: dict = {"value": "", "until": 0.0}
_token_lock = threading.Lock()


class SandboxError(RuntimeError):
    """The sandbox itself failed; never the model's code."""


def _http(method: str, url: str, bearer: str, body: dict | None = None, timeout: float = 60.0):
    request = urllib.request.Request(
        url, method=method, data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": f"Bearer {bearer}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as error:
        raise SandboxError(f"{method} {url.split('?')[0]}: HTTP {error.code} {error.read().decode(errors='replace')[:300]}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise SandboxError(f"{method} {url.split('?')[0]}: {error}") from None


def _http_retry(method: str, url: str, bearer, body: dict | None = None, timeout: float = 60.0, tries: int = 40):
    """_http, waiting and trying again while Baseten answers 429 (too many sandboxes at once, or too many calls).
    `bearer` may be a function, so that a token minted while waiting is used."""
    for attempt in range(tries):
        try:
            return _http(method, url, bearer() if callable(bearer) else bearer, body, timeout)
        except SandboxError as error:
            if "HTTP 429" not in str(error) or attempt == tries - 1:
                raise
            time.sleep(min(60, 5 + 5 * attempt) + random.random() * 5)


def _baseten_token() -> str:
    """A sandbox access token, minted from the API key and reused until shortly before it expires (two hours)."""
    with _token_lock:
        if time.time() > _token["until"]:
            key = os.environ.get("BASETEN_API_KEY", "")
            if not key:
                raise SandboxError("BASETEN_API_KEY is not set")
            _token["value"] = _http_retry("POST", f"{BASETEN_API}/token", key, {"scopes": ["sandboxes"]})["token"]
            _token["until"] = time.time() + 90 * 60
        return _token["value"]


def sweep() -> int:
    """Delete every sandbox whose name starts with replscout-. Returns how many were asked to go."""
    token = _baseten_token()
    listed = _http("GET", f"{BASETEN_API}/sandboxes/instances", token)
    records = listed if isinstance(listed, list) else next((v for v in listed.values() if isinstance(v, list)), [])
    names = [r["name"] for r in records if r.get("name", "").startswith("replscout-") and r.get("status") not in ("TERMINATED", "DELETING")]
    for name in names:
        _http("DELETE", f"{BASETEN_API}/sandboxes/instances/{name}", token)
    return len(names)


def _memory_cap() -> None:
    """A local REPL's heap is capped (REPLSCOUT_REPL_MEMORY_GB, default 4) as docker's --memory caps the docker one: one
    episode that builds a huge array must fail with MemoryError in its own REPL, not take the machine down."""
    limit = int(float(os.environ.get("REPLSCOUT_REPL_MEMORY_GB", "4")) * 2**30)
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))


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
        elif backend == "baseten":
            self.process = None
            self._start_baseten(image)
            return
        elif backend == "local":
            # One interpreter per package set where a job installed them in separate environments (hf_job.py).
            own = os.environ.get("REPLSCOUT_PYTHON_" + "".join(c if c.isalnum() else "_" for c in (image or "")))
            command = [own or "python3", "-u", str(self.dir / "repl_server.py")]
            path = [str(self.dir / "lib")]
            if image in vendor.IMAGES and not own:  # real packages from pinned wheels kept in the repository (vendor.py)
                path.append(str(vendor.site_dir(vendor.IMAGES[image])))
            # The model's code must not see this process's environment: it holds tokens (HF_TOKEN, API keys), and
            # whatever the code prints ends up in records that are later published.
            env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONPATH": os.pathsep.join(path),
                   "PYTHONDONTWRITEBYTECODE": "1", "HOME": str(self.dir), "LANG": "C.UTF-8",
                   "CUDA_VISIBLE_DEVICES": ""}  # no task needs a GPU, and a REPL that imports torch then holds no CUDA context
        else:
            raise ValueError(f"unknown sandbox backend {backend!r}")
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
            cwd=self.dir if backend == "local" else None, preexec_fn=_memory_cap if backend == "local" else None,
        )
        ready = self._read(STARTUP_SECONDS)
        if not ready.get("ready"):
            raise SandboxError(f"REPL did not start: {ready}")

    def _start_baseten(self, image: str | None) -> None:
        token = _baseten_token()
        # A sandbox left behind by a killed run lives a week by default: `python sandbox.py --sweep` removes them.
        body = {"name": self.name, "memory": 1024, "cpu": 1, "labels": {"project": "replscout"}}
        custom = os.environ.get("REPLSCOUT_BASETEN_IMAGE") or (image if image and image.startswith("sandbox/") else None)
        if custom:
            body["image"] = custom
        try:
            record = _http_retry("POST", f"{BASETEN_API}/sandboxes/instances", _baseten_token, body, timeout=180)
            self.url = record["url"].rstrip("/")
            for path in sorted(p for p in self.dir.rglob("*") if p.is_file()):
                relative = path.relative_to(self.dir).as_posix()
                _http("PUT", f"{self.url}/filesystem//opt/replscout/{relative}", token, {"content": path.read_text()})
            _http("PUT", f"{self.url}/filesystem//opt/replscout/repl_http.py", token, {"content": (HERE / "repl_http.py").read_text()})
            requirements = REQUIREMENTS.get(image or "")
            if requirements:
                _http("PUT", f"{self.url}/filesystem//opt/replscout/requirements.txt", token, {"content": (HERE / requirements).read_text()})
                done = _http("POST", f"{self.url}/process", token, {
                    "command": "set -o pipefail; pip install -q --no-cache-dir --disable-pip-version-check --break-system-packages -r /opt/replscout/requirements.txt 2>&1 | tail -5",
                    "waitForCompletion": True,
                }, timeout=600)
                if done.get("exitCode"):
                    raise SandboxError(f"installing {requirements} failed: {(done.get('stdout') or '')[-400:]}")
            _http("POST", f"{self.url}/process", token, {
                "command": f"cd /tmp && PYTHONPATH=/opt/replscout/lib PYTHONDONTWRITEBYTECODE=1 python3 -u /opt/replscout/repl_http.py {BASETEN_PORT}",
                "name": "repl", "keepAlive": True, "waitForPorts": [BASETEN_PORT],
            }, timeout=STARTUP_SECONDS)
            ready = _http("GET", f"{self.url}/port/{BASETEN_PORT}/", token)
        except SandboxError:
            self.close()
            raise
        if not ready.get("ready"):
            self.close()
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
        if self.backend == "baseten":
            try:
                reply = _http("POST", f"{self.url}/port/{BASETEN_PORT}/", _baseten_token(), {"code": code, "timeout": timeout}, timeout=timeout + GRACE_SECONDS + 10)
            except SandboxError:
                return "The REPL process died (out of memory or killed). Its state is lost.", True
            return reply["output"], bool(reply["error"])
        try:
            self.process.stdin.write((json.dumps({"code": code, "timeout": timeout}) + "\n").encode())
            self.process.stdin.flush()
            reply = self._read(timeout + GRACE_SECONDS)
        except (SandboxError, BrokenPipeError, OSError):
            self.close()
            return "The REPL process died (out of memory or killed). Its state is lost.", True
        return reply["output"], bool(reply["error"])

    def close(self) -> None:
        if self.backend == "baseten":
            try:
                _http("DELETE", f"{BASETEN_API}/sandboxes/instances/{self.name}", _baseten_token())
            except SandboxError:
                pass  # `python sandbox.py --sweep` removes what is left
            shutil.rmtree(self.dir, ignore_errors=True)
            return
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


if __name__ == "__main__":
    import sys

    if "--sweep" in sys.argv:
        print(f"asked {sweep()} sandbox(es) to stop")
