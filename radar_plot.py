"""雷达图绘制（与 app 解耦，每次分析传入新数据强制刷新）。"""

from __future__ import annotations

import plotly.graph_objects as go

RADAR_DIMS = ["技术能力", "项目经验", "行业匹配", "学历背景", "软技能", "工具掌握"]
INVALID_LABELS = {
    "dimensions", "user_scores", "jd_requirements",
    "labels", "维度", "resume_scores", "jd_scores", "简历得分", "岗位要求",
}


def _to_float(val) -> float:
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, list) and val:
        return _to_float(val[0])
    if isinstance(val, str):
        clean = "".join(c for c in val if c.isdigit() or c == ".")
        return float(clean) if clean else 0.0
    return 0.0


def _norm_list(raw, n: int = 6) -> list[float]:
    if raw is None:
        return [0.0] * n
    if isinstance(raw, dict):
        raw = list(raw.values())
    if not isinstance(raw, list):
        raw = [raw]
    scores = [_to_float(x) for x in raw]
    while len(scores) < n:
        scores.append(0.0)
    return scores[:n]


def parse_radar_data(radar: dict) -> tuple[list[str], list[float], list[float]] | None:
    if not radar or not isinstance(radar, dict):
        return None
    dims = radar.get("dimensions") or radar.get("labels") or list(RADAR_DIMS)
    if isinstance(dims, str):
        dims = [d.strip() for d in dims.replace("，", ",").split(",") if d.strip()]
    labels = [str(d) for d in dims] if isinstance(dims, list) else list(RADAR_DIMS)
    if any(lb in INVALID_LABELS or lb.lower() in INVALID_LABELS for lb in labels):
        labels = list(RADAR_DIMS)
    while len(labels) < 6:
        for name in RADAR_DIMS:
            if len(labels) >= 6:
                break
            if name not in labels:
                labels.append(name)
    labels = labels[:6]

    resume = _norm_list(radar.get("user_scores") or radar.get("resume_scores"), 6)
    jd = _norm_list(radar.get("jd_requirements") or radar.get("jd_scores"), 6)
    return labels, resume, jd


def build_radar_figure(radar: dict) -> go.Figure | None:
    parsed = parse_radar_data(radar)
    if not parsed:
        return None
    labels, resume_scores, jd_scores = parsed
    labels_c = labels + [labels[0]]
    resume_c = resume_scores + [resume_scores[0]]
    jd_c = jd_scores + [jd_scores[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=jd_c,
            theta=labels_c,
            fill="toself",
            name="岗位要求 (JD)",
            line=dict(color="#95a5a6", width=2),
            marker=dict(color="#95a5a6", size=8),
            fillcolor="rgba(149, 165, 166, 0.35)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=resume_c,
            theta=labels_c,
            fill="toself",
            name="简历能力",
            line=dict(color="#6c5ce7", width=2),
            marker=dict(color="#6c5ce7", size=8),
            fillcolor="rgba(108, 92, 231, 0.35)",
        )
    )
    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="#e0e0e0"),
            angularaxis=dict(tickfont=dict(size=12), gridcolor="#e0e0e0"),
        ),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        height=450,
        margin=dict(t=60, b=40, l=60, r=60),
        uirevision=str(hash(tuple(resume_scores) + tuple(jd_scores))),
    )
    return fig


def render_radar_block(radar: dict, *, chart_key: str, resume_name: str = "", jd_name: str = ""):
    import streamlit as st

    parsed = parse_radar_data(radar)
    if not parsed:
        st.warning("无法获取雷达图数据。")
        return
    labels, resume_s, jd_s = parsed
    if resume_name or jd_name:
        st.caption(f"基于文件：{resume_name} · {jd_name}")
    st.caption(
        "本次分析数据指纹（简历分/岗位要求）： "
        + " | ".join(f"{labels[i]}:{resume_s[i]:.0f}/{jd_s[i]:.0f}" for i in range(6))
    )
    fig = build_radar_figure(radar)
    if fig is None:
        st.warning("雷达图构建失败。")
        return
    st.plotly_chart(fig, use_container_width=True, key=chart_key)
