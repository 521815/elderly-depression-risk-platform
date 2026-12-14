"""Dedicated MLX runtime for semantic analysis and planner JSON tasks."""

from __future__ import annotations

import atexit
import os
import subprocess
import threading
import time
from pathlib import Path

import requests

from .config import OUTPUT_DIR


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENV_PYTHON = PROJECT_ROOT / "data/local_llm_venv/bin/python"
MODEL_PATH = Path(
    os.getenv(
        "LOCAL_LLM_SEMANTIC_MODEL_PATH",
        str(PROJECT_ROOT / "data/models/Qwen2.5-1.5B-Instruct"),
    )
)
ADAPTER_PATH = Path(
    os.getenv(
        "LOCAL_LLM_SEMANTIC_ADAPTER_PATH",
        str(
            PROJECT_ROOT
            / "data/models/qwen2.5-1.5b-semantic-planner-lora"
        ),
    )
)
PORT = int(os.getenv("LOCAL_LLM_SEMANTIC_PORT", "8082"))
HOST = os.getenv("LOCAL_LLM_SEMANTIC_HOST", "127.0.0.1")
BASE_URL = f"http://{HOST}:{PORT}"
LOG_PATH = OUTPUT_DIR / "local_llm_semantic_server.log"
TIMEOUT = max(5.0, float(os.getenv("LOCAL_LLM_SEMANTIC_TIMEOUT", "30")))

_LOCK = threading.Lock()
_PROCESS: subprocess.Popen | None = None
_LOG_HANDLE = None
_WARMUP_THREAD: threading.Thread | None = None
_FAILURES = 0
_RETRY_NOT_BEFORE = 0.0


def semantic_runtime_available() -> bool:
    return VENV_PYTHON.exists() and MODEL_PATH.exists()


def _health_check(timeout: float = 1.0) -> bool:
    try:
        response = requests.get(f"{BASE_URL}/v1/models", timeout=timeout)
        return response.status_code == 200
    except requests.RequestException:
        return False


def _mark_ready() -> None:
    global _FAILURES, _RETRY_NOT_BEFORE
    _FAILURES = 0
    _RETRY_NOT_BEFORE = 0.0


def _mark_failed() -> None:
    global _FAILURES, _RETRY_NOT_BEFORE
    _FAILURES += 1
    backoff = min(300, 15 * (2 ** min(_FAILURES - 1, 4)))
    _RETRY_NOT_BEFORE = time.monotonic() + backoff


def _stop_server() -> None:
    global _PROCESS, _LOG_HANDLE
    if _PROCESS is not None and _PROCESS.poll() is None:
        _PROCESS.terminate()
        try:
            _PROCESS.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _PROCESS.kill()
    _PROCESS = None
    if _LOG_HANDLE is not None:
        _LOG_HANDLE.close()
        _LOG_HANDLE = None


atexit.register(_stop_server)


def _ensure_server() -> bool:
    global _PROCESS, _LOG_HANDLE
    if _health_check():
        _mark_ready()
        return True
    if time.monotonic() < _RETRY_NOT_BEFORE:
        return False
    with _LOCK:
        if _health_check():
            _mark_ready()
            return True
        if _PROCESS is not None and _PROCESS.poll() is None:
            return False
        command = [
            str(VENV_PYTHON),
            "-m",
            "mlx_lm.server",
            "--model",
            str(MODEL_PATH),
            "--host",
            HOST,
            "--port",
            str(PORT),
            "--max-tokens",
            "260",
            "--log-level",
            "WARNING",
        ]
        if ADAPTER_PATH.exists():
            command.extend(["--adapter-path", str(ADAPTER_PATH)])
        env = dict(os.environ)
        env["MLX_MPI_LIBNAME"] = "/nonexistent"
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        _LOG_HANDLE = LOG_PATH.open("a", encoding="utf-8")
        try:
            _PROCESS = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                env=env,
                stdout=_LOG_HANDLE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError:
            _LOG_HANDLE.close()
            _LOG_HANDLE = None
            _mark_failed()
            return False
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if _PROCESS.poll() is not None:
                _stop_server()
                _mark_failed()
                return False
            if _health_check():
                _mark_ready()
                return True
            time.sleep(0.5)
        _stop_server()
        _mark_failed()
        return False


def warmup_semantic_runtime(wait: bool = False) -> dict[str, object]:
    global _WARMUP_THREAD
    if not semantic_runtime_available():
        return {"ready": False, "started": False, "reason": "unavailable"}
    if _health_check():
        _mark_ready()
        return {"ready": True, "started": False, "reason": "already_ready"}
    if _WARMUP_THREAD is None or not _WARMUP_THREAD.is_alive():
        _WARMUP_THREAD = threading.Thread(
            target=_ensure_server,
            name="local-semantic-warmup",
            daemon=True,
        )
        _WARMUP_THREAD.start()
    if wait and _WARMUP_THREAD is not None:
        _WARMUP_THREAD.join(timeout=95)
    ready = _health_check()
    return {
        "ready": ready,
        "started": True,
        "reason": "ready" if ready else "warming",
    }


def request_semantic_completion(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.0,
    top_p: float = 0.8,
    max_tokens: int = 220,
) -> str | None:
    if not semantic_runtime_available() or not _ensure_server():
        return None
    payload = {
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    try:
        response = requests.post(
            f"{BASE_URL}/v1/chat/completions",
            json=payload,
            timeout=TIMEOUT,
        )
        response.raise_for_status()
        return (
            response.json()
            .get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
        )
    except (requests.RequestException, ValueError, IndexError):
        return None
