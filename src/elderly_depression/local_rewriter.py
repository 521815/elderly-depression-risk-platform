"""Local MLX model rewriter for rule-generated counselling drafts."""

from __future__ import annotations

import atexit
import os
import re
import subprocess
import threading
import time
from difflib import SequenceMatcher
from pathlib import Path

import requests

from .config import OUTPUT_DIR


PROJECT_ROOT = Path(__file__).resolve().parents[2]
VENV_PYTHON = PROJECT_ROOT / "data/local_llm_venv/bin/python"
MODEL_PATH = Path(
    os.getenv(
        "LOCAL_LLM_MODEL_PATH",
        str(PROJECT_ROOT / "data/models/Qwen2.5-1.5B-Instruct"),
    )
)
SERVER_HOST = os.getenv("LOCAL_LLM_HOST", "127.0.0.1")
SERVER_PORT = int(os.getenv("LOCAL_LLM_PORT", "8081"))
BASE_URL = f"http://{SERVER_HOST}:{SERVER_PORT}"
LOG_PATH = OUTPUT_DIR / "local_llm_server.log"

_LOCK = threading.Lock()
_PROCESS: subprocess.Popen | None = None
_LOG_HANDLE = None


def local_rewrite_available() -> bool:
    return bool(
        VENV_PYTHON.exists()
        and MODEL_PATH.exists()
    )


def _health_check(timeout: float = 1.0) -> bool:
    try:
        response = requests.get(f"{BASE_URL}/v1/models", timeout=timeout)
        return response.status_code == 200
    except requests.RequestException:
        return False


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
        return True
    with _LOCK:
        if _health_check():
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
            SERVER_HOST,
            "--port",
            str(SERVER_PORT),
            "--temp",
            "0.2",
            "--top-p",
            "0.9",
            "--max-tokens",
            "220",
            "--log-level",
            "WARNING",
        ]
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
            return False
        deadline = time.monotonic() + 75
        while time.monotonic() < deadline:
            if _PROCESS.poll() is not None:
                return False
            if _health_check():
                return True
            time.sleep(0.5)
        return False


def _normalise(text: str) -> str:
    return re.sub(r"[\s，,。！!？?；;：:\"'“”‘’（）()]", "", str(text or ""))


def _valid_rewrite(draft: str, candidate: str) -> bool:
    if not candidate or len(candidate) < 18:
        return False
    if candidate.count("？") + candidate.count("?") > 1:
        return False
    if any(
        phrase in candidate
        for phrase in ["你得了抑郁症", "已经确诊", "肯定是抑郁", "就是抑郁症"]
    ):
        return False
    if "您" in draft and "您" not in candidate:
        return False
    if any(term in draft for term in ["不能", "不要", "不可以"]) and not any(
        term in candidate for term in ["不能", "不要", "不可以", "无法"]
    ):
        return False
    action_terms = ["可以", "建议", "试试", "记录", "联系", "求助", "应该", "尽量"]
    if any(term in draft for term in action_terms) and not any(
        term in candidate for term in action_terms
    ):
        return False
    ratio = SequenceMatcher(None, _normalise(draft), _normalise(candidate)).ratio()
    length_ratio = len(candidate) / max(1, len(draft))
    return ratio >= 0.52 and 0.55 <= length_ratio <= 1.55


def rewrite_draft(user_text: str, draft: str) -> str:
    if not local_rewrite_available() or not _ensure_server():
        return draft
    prompt = (
        f"用户说：{user_text}\n"
        "请把下面草稿改得更自然、更像有经验的老年心理访谈员。"
        "必须保留原意、事实、建议和安全边界，不增加诊断或新事实。"
        "直接输出完整改写结果：\n"
        f"{draft}"
    )
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": 220,
    }
    try:
        response = requests.post(
            f"{BASE_URL}/v1/chat/completions",
            json=payload,
            timeout=45,
        )
        response.raise_for_status()
        candidate = (
            response.json()
            .get("choices", [{}])[0]
            .get("message", {})
            .get("content", "")
            .strip()
        )
    except (requests.RequestException, ValueError, IndexError):
        return draft
    return candidate if _valid_rewrite(draft, candidate) else draft
