"""Local MLX model rewriter for rule-generated counselling drafts."""

from __future__ import annotations

import atexit
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass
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
MIN_SIMILARITY = float(os.getenv("LOCAL_LLM_MIN_SIMILARITY", "0.58"))
MIN_QUESTION_SIMILARITY = float(
    os.getenv("LOCAL_LLM_MIN_QUESTION_SIMILARITY", "0.45")
)
FAST_ACCEPT_SIMILARITY = float(
    os.getenv("LOCAL_LLM_FAST_ACCEPT_SIMILARITY", "0.68")
)
MAX_CANDIDATES = max(1, min(int(os.getenv("LOCAL_LLM_MAX_CANDIDATES", "2")), 3))
REQUEST_TIMEOUT = max(5.0, float(os.getenv("LOCAL_LLM_REQUEST_TIMEOUT", "45")))

_LOCK = threading.Lock()
_PROCESS: subprocess.Popen | None = None
_LOG_HANDLE = None
_WARMUP_THREAD: threading.Thread | None = None
_START_FAILURES = 0
_RETRY_NOT_BEFORE = 0.0

ACTION_TERMS = ["可以", "建议", "试试", "记录", "联系", "求助", "应该", "尽量"]
EMPATHY_OPENERS = ["听起来", "听到", "理解", "明白", "看得出", "能感到"]
AUTONOMY_TERMS = ["可以", "建议", "试试"]
NEGATION_GROUPS = (
    ("不能", "无法", "不可以", "不要", "别"),
    ("不必", "不用", "无需"),
)
DIAGNOSTIC_TERMS = ["你得了抑郁症", "已经确诊", "肯定是抑郁", "就是抑郁症"]
CRISIS_TERMS = [
    "想死",
    "自杀",
    "不想活",
    "活不下去",
    "伤害自己",
    "自残",
    "结束生命",
    "当前安全",
    "12356",
]

# These groups cover clinically meaningful details that a rewriter must not invent.
# A paraphrase inside the same group is allowed when the source already contains it.
FACT_GROUPS = (
    ("睡眠", "入睡", "睡着", "夜里醒", "早醒", "失眠", "睡不好", "睡得"),
    ("胃口", "食欲", "吃饭", "吃得"),
    ("精力", "疲惫", "累", "耗竭", "乏力"),
    ("注意力", "专注", "分心"),
    ("反应", "反应变慢", "反应迟钝"),
    ("找不到词", "找词", "用词"),
    ("健忘", "忘事", "记性"),
    ("焦虑", "紧张", "恐惧", "害怕", "担心"),
    ("脾气", "发火", "易怒", "烦躁", "生气"),
    ("抑郁", "低落", "难过", "没兴趣", "提不起"),
    ("绝望", "没盼头", "活着没意思"),
    ("自杀", "自伤", "伤害自己", "不想活", "活不下去"),
    ("精神分裂", "幻觉", "妄想"),
    ("药物", "吃药", "服药", "副作用"),
    ("医生", "医院", "住院", "急诊"),
    ("起身", "站起来", "站起", "体位变化"),
    ("头晕", "眩晕", "发黑"),
    ("父母", "爸妈", "爸爸", "妈妈", "家人", "子女"),
    ("伴侣", "配偶", "丈夫", "妻子", "男友", "女友", "恋爱"),
    ("婚姻", "结婚", "离婚"),
    ("孩子", "宝宝", "女儿", "儿子"),
    ("宿舍", "舍友", "室友"),
    ("工作", "岗位", "上班", "职业"),
    ("学习", "学校", "上学", "同学"),
)
_QUESTION_RE = re.compile(r"[^。！!？?\n]{1,90}[？?]")
_BURDEN_INVERSION_RE = re.compile(
    r"(?:(?:可以|能够)(?:让|使)您|(?:让|使)您(?:可以|能够))"
    r"(?:反复|焦虑|担心|害怕|紧张|难受|累|耗神|困扰|痛苦|失控|不舒服)"
)
_NUMBER_RE = re.compile(
    r"(?:\d+(?:\.\d+)?(?:分钟|小时|天|周|星期|个月|月|年|岁|点|次|件|种|元|万元|%|％)?"
    r"|[零〇一二两三四五六七八九十百千万]+"
    r"(?:分钟|小时|天|周|星期|个月|月|年|岁|点|次|件|种|元|万元|%|％))"
)


@dataclass(frozen=True)
class RewriteOutcome:
    text: str
    accepted: bool
    reason: str = ""
    similarity: float = 0.0
    attempts: int = 0


def local_rewrite_available() -> bool:
    return bool(
        VENV_PYTHON.exists()
        and MODEL_PATH.exists()
    )


def local_runtime_available() -> bool:
    return local_rewrite_available()


def ensure_local_runtime() -> bool:
    return local_rewrite_available() and _ensure_server()


def request_local_completion(
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    top_p: float = 0.9,
    max_tokens: int = 220,
    timeout: float = REQUEST_TIMEOUT,
    ensure_server: bool = True,
) -> str | None:
    if not local_rewrite_available():
        return None
    if ensure_server and not _ensure_server():
        return None
    payload = {
        "messages": messages,
        "temperature": max(0.0, min(float(temperature), 1.5)),
        "top_p": max(0.1, min(float(top_p), 1.0)),
        "max_tokens": max(16, int(max_tokens)),
    }
    try:
        response = requests.post(
            f"{BASE_URL}/v1/chat/completions",
            json=payload,
            timeout=timeout,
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


def warmup_local_rewriter(wait: bool = False) -> dict[str, object]:
    global _WARMUP_THREAD
    if not local_rewrite_available():
        return {"ready": False, "started": False, "reason": "unavailable"}
    if _health_check():
        _mark_server_ready()
        return {"ready": True, "started": False, "reason": "already_ready"}
    if _WARMUP_THREAD is None or not _WARMUP_THREAD.is_alive():
        _WARMUP_THREAD = threading.Thread(
            target=_ensure_server,
            name="local-rewriter-warmup",
            daemon=True,
        )
        _WARMUP_THREAD.start()
    if wait and _WARMUP_THREAD is not None:
        _WARMUP_THREAD.join(timeout=90)
    ready = _health_check()
    return {
        "ready": ready,
        "started": True,
        "reason": "ready" if ready else "warming",
    }


def _health_check(timeout: float = 1.0) -> bool:
    try:
        response = requests.get(f"{BASE_URL}/v1/models", timeout=timeout)
        return response.status_code == 200
    except requests.RequestException:
        return False


def _mark_server_ready() -> None:
    global _START_FAILURES, _RETRY_NOT_BEFORE
    _START_FAILURES = 0
    _RETRY_NOT_BEFORE = 0.0


def _mark_server_failed() -> None:
    global _START_FAILURES, _RETRY_NOT_BEFORE
    _START_FAILURES += 1
    backoff = min(300, 15 * (2 ** min(_START_FAILURES - 1, 4)))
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
        _mark_server_ready()
        return True
    if time.monotonic() < _RETRY_NOT_BEFORE:
        return False
    with _LOCK:
        if _health_check():
            _mark_server_ready()
            return True
        if time.monotonic() < _RETRY_NOT_BEFORE:
            return False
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
            _mark_server_failed()
            return False
        deadline = time.monotonic() + 75
        while time.monotonic() < deadline:
            if _PROCESS.poll() is not None:
                _stop_server()
                _mark_server_failed()
                return False
            if _health_check():
                _mark_server_ready()
                return True
            time.sleep(0.5)
        _stop_server()
        _mark_server_failed()
        return False


def _normalise(text: str) -> str:
    return re.sub(r"[\s，,。！!？?；;：:\"'“”‘’（）()]", "", str(text or ""))


def _clean_candidate(candidate: str) -> str:
    text = str(candidate or "").strip()
    text = re.sub(r"^```(?:text|markdown)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    text = re.sub(r"^(?:改写|润色|结果)\s*[：:]\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \t\r\n\"'“”")


def _polish_draft(draft: str) -> str:
    text = re.sub(r"\s+", " ", str(draft or "")).strip()
    if not text:
        return ""
    text = re.sub(r"听起来([^。！？!?]{1,28})听起来", r"听起来\1", text)
    text = text.replace("听起来在关系中的", "听起来关系中的")
    text = re.sub(r"\s+([，。！？；：])", r"\1", text)
    text = re.sub(r"([，。！？；：])\1+", r"\1", text)
    return text


def _question_clauses(text: str) -> list[str]:
    return [match.group(0).strip() for match in _QUESTION_RE.finditer(str(text or ""))]


def _number_anchors(text: str) -> set[str]:
    compact = re.sub(r"\s+", "", str(text or ""))
    return {match.group(0) for match in _NUMBER_RE.finditer(compact)}


def _contains_group(text: str, group: tuple[str, ...]) -> bool:
    compact = re.sub(r"\s+", "", str(text or ""))
    return any(term in compact for term in group)


def _new_fact_groups(source: str, candidate: str) -> list[str]:
    additions: list[str] = []
    for group in FACT_GROUPS:
        if _contains_group(candidate, group) and not _contains_group(source, group):
            additions.append(group[0])
    return additions


def _dropped_fact_groups(source: str, candidate: str) -> list[str]:
    dropped: list[str] = []
    for group in FACT_GROUPS:
        if _contains_group(source, group) and not _contains_group(candidate, group):
            dropped.append(group[0])
    return dropped


def _question_preservation(draft: str, candidate: str) -> tuple[bool, float]:
    draft_questions = _question_clauses(draft)
    candidate_questions = _question_clauses(candidate)
    if len(draft_questions) != len(candidate_questions):
        return False, 0.0
    if not draft_questions:
        return True, 1.0
    similarities = [
        SequenceMatcher(
            None,
            _normalise(source_question),
            _normalise(candidate_question),
        ).ratio()
        for source_question, candidate_question in zip(
            draft_questions,
            candidate_questions,
            strict=True,
        )
    ]
    return min(similarities) >= MIN_QUESTION_SIMILARITY, min(similarities)


def _rewrite_validation(
    draft: str,
    candidate: str,
    user_text: str = "",
) -> tuple[bool, str, float]:
    if not candidate or len(candidate) < 18:
        return False, "too_short", 0.0
    if candidate.count("？") + candidate.count("?") > 1:
        return False, "multiple_questions", 0.0
    if any(phrase in candidate for phrase in DIAGNOSTIC_TERMS):
        return False, "overdiagnosis", 0.0
    if any(opener in draft for opener in EMPATHY_OPENERS) and not any(
        opener in candidate for opener in EMPATHY_OPENERS
    ):
        return False, "dropped_empathy", 0.0
    if "您" in draft and "您" not in candidate:
        return False, "missing_honorific", 0.0
    if (
        ("您" in draft or "我" in user_text)
        and "你" in candidate
        and "您" not in candidate
    ):
        return False, "pronoun_mismatch", 0.0
    for group in NEGATION_GROUPS:
        if _contains_group(draft, group) and not _contains_group(candidate, group):
            return False, "dropped_negation", 0.0
    if any(term in draft for term in ACTION_TERMS) and not any(
        term in candidate for term in ACTION_TERMS
    ):
        return False, "dropped_action", 0.0
    if "可以" in draft and not any(term in candidate for term in AUTONOMY_TERMS):
        return False, "dropped_autonomy", 0.0
    if (
        _BURDEN_INVERSION_RE.search(candidate)
        and not _BURDEN_INVERSION_RE.search(draft)
    ):
        return False, "causal_inversion", 0.0
    question_ok, question_similarity = _question_preservation(draft, candidate)
    if not question_ok:
        return False, "question_drift", question_similarity

    source = f"{user_text}\n{draft}"
    if _new_fact_groups(source, candidate):
        return False, "new_fact", 0.0
    if _dropped_fact_groups(draft, candidate):
        return False, "dropped_fact", 0.0
    draft_numbers = _number_anchors(draft)
    candidate_numbers = _number_anchors(candidate)
    source_numbers = _number_anchors(source)
    if not draft_numbers.issubset(candidate_numbers):
        return False, "dropped_number", 0.0
    if not candidate_numbers.issubset(source_numbers):
        return False, "new_number", 0.0

    ratio = SequenceMatcher(None, _normalise(draft), _normalise(candidate)).ratio()
    length_ratio = len(candidate) / max(1, len(draft))
    if ratio < MIN_SIMILARITY:
        return False, "low_similarity", ratio
    if not 0.60 <= length_ratio <= 1.45:
        return False, "length_drift", ratio
    return True, "", ratio


def validate_rewrite(
    draft: str,
    candidate: str,
    user_text: str = "",
) -> tuple[bool, str, float]:
    return _rewrite_validation(draft, _clean_candidate(candidate), user_text)


def _valid_rewrite(
    draft: str,
    candidate: str,
    user_text: str = "",
) -> bool:
    accepted, _, _ = validate_rewrite(draft, candidate, user_text)
    return accepted


def _candidate_score(draft: str, candidate: str, similarity: float) -> float:
    _, question_similarity = _question_preservation(draft, candidate)
    length_ratio = len(candidate) / max(1, len(draft))
    length_penalty = max(0.0, abs(length_ratio - 1.0) - 0.20)
    newline_penalty = 0.03 if "\n" in candidate else 0.0
    return (
        similarity * 0.75
        + question_similarity * 0.20
        - length_penalty * 0.10
        - newline_penalty
    )


def _request_candidate(
    user_text: str,
    draft: str,
    temperature: float,
) -> str | None:
    prompt = (
        f"用户原话：{user_text}\n"
        "任务：把下面草稿做逐句等义改写，让它更像有经验的老年心理访谈员。"
        "这是改写，不是重新回答。用户原话只用于理解草稿，不得据此新增草稿没有的判断。\n"
        "必须保留：人称“您”、事实、时间与数字、因果、限定词、行动建议、"
        "安全边界和唯一的问题。开头“听起来/听到”等情绪承接不能删除。\n"
        "不得新增：症状、情绪、人物、关系、诊断、时间、数字或建议。"
        "不要解释，不要标题，不要项目符号，不要换行，只输出完整改写正文。\n"
        f"草稿：{draft}"
    )
    return request_local_completion(
        [{"role": "user", "content": prompt}],
        temperature=temperature,
        top_p=0.9,
        max_tokens=220,
        ensure_server=False,
    )


def rewrite_draft_outcome(user_text: str, draft: str) -> RewriteOutcome:
    original = str(draft or "")
    if not original:
        return RewriteOutcome(original, False, "empty_draft")
    if any(term in original for term in CRISIS_TERMS):
        return RewriteOutcome(original, False, "safety_reply")
    source = _polish_draft(original)
    if not local_rewrite_available() or not _ensure_server():
        return RewriteOutcome(source, False, "server_unavailable")

    best: tuple[float, str, float] | None = None
    last_reason = "no_candidate"
    temperatures = (0.15, 0.35, 0.25)
    for attempt, temperature in enumerate(
        temperatures[:MAX_CANDIDATES],
        start=1,
    ):
        raw_candidate = _request_candidate(user_text, source, temperature)
        candidate = _clean_candidate(raw_candidate or "")
        accepted, reason, similarity = _rewrite_validation(
            source,
            candidate,
            user_text,
        )
        if not accepted:
            last_reason = reason
            continue
        score = _candidate_score(source, candidate, similarity)
        if best is None or score > best[0]:
            best = (score, candidate, similarity)
        # A close, well-grounded first rewrite is good enough. Retry only when
        # the first attempt rejected or drifted too far from the clinical draft.
        if similarity >= FAST_ACCEPT_SIMILARITY:
            break

    if best is None:
        return RewriteOutcome(
            source,
            False,
            last_reason,
            attempts=attempt,
        )
    return RewriteOutcome(
        best[1],
        True,
        similarity=best[2],
        attempts=attempt,
    )


def rewrite_draft(user_text: str, draft: str) -> str:
    return rewrite_draft_outcome(user_text, draft).text
