"""
跨 Streamlit 页面共享简历/JD/分析结果（session_state + 本地 JSON 双保险）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / ".user_session"
CACHE_FILE = CACHE_DIR / "context.json"


def save_context(
    resume_text: str,
    jd_text: str,
    analysis_result: dict | None = None,
    *,
    resume_filename: str = "",
    jd_filename: str = "",
    file_fingerprint: str = "",
) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "resume_text": resume_text or "",
        "jd_text": jd_text or "",
        "resume_filename": resume_filename,
        "jd_filename": jd_filename,
        "file_fingerprint": file_fingerprint,
        "analysis_result": analysis_result or {},
    }
    CACHE_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def load_context() -> dict[str, Any]:
    if not CACHE_FILE.exists():
        return {}
    try:
        return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def sync_to_session_state() -> bool:
    """将本地缓存同步到 st.session_state，返回是否成功加载到文本。"""
    import streamlit as st

    ctx = load_context()
    if not ctx:
        return False

    if ctx.get("resume_text"):
        st.session_state["resume_text"] = ctx["resume_text"]
    if ctx.get("jd_text"):
        st.session_state["jd_text"] = ctx["jd_text"]
    if ctx.get("analysis_result"):
        st.session_state["analysis_result"] = ctx["analysis_result"]
    if ctx.get("resume_filename"):
        st.session_state["resume_filename"] = ctx["resume_filename"]
    if ctx.get("jd_filename"):
        st.session_state["jd_filename"] = ctx["jd_filename"]
    if ctx.get("file_fingerprint"):
        st.session_state["analyzed_fingerprint"] = ctx["file_fingerprint"]
    return bool(st.session_state.get("resume_text") and st.session_state.get("jd_text"))


def get_resume_jd_from_session() -> tuple[str, str]:
    import streamlit as st

    if not st.session_state.get("resume_text") or not st.session_state.get("jd_text"):
        sync_to_session_state()
    return (
        st.session_state.get("resume_text", ""),
        st.session_state.get("jd_text", ""),
    )
