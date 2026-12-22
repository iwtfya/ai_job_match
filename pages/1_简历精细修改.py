import os
import sys
import streamlit as st

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.append(root_dir)

from engine import CareerSyncEngine
from session_persist import get_resume_jd_from_session, save_context, sync_to_session_state

st.set_page_config(page_title="AI 简历深度诊断", layout="centered", page_icon="📼")

st.markdown("""
    <style>
        [data-testid="stSidebar"] {display: none;}
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
    </style>
""", unsafe_allow_html=True)

# 顶部固定返回按钮
col_top_left, col_top_right = st.columns([1, 5])
with col_top_left:
    if st.button("← 返回主页", type="primary"):
        st.switch_page("app.py")

st.title("📼 AI 简历深度诊断报告")
st.markdown("本页 **深度精修** 由云端 API 生成，使用主页已分析的简历与 JD。")
st.markdown("---")

sync_to_session_state()
resume_text, jd_text = get_resume_jd_from_session()
analysis = st.session_state.get("analysis_result", {})
deep = analysis.get("deep_refinement", {})

if resume_text and jd_text:
    rname = st.session_state.get("resume_filename", "简历")
    jname = st.session_state.get("jd_filename", "JD")
    st.caption(f"已载入：{rname} + {jname}（简历 {len(resume_text)} 字，JD {len(jd_text)} 字）")
else:
    st.warning("未检测到简历/JD。请返回主页上传并点击「开始智能分析」。")
    if st.button("返回主页", type="primary"):
        st.switch_page("app.py")
    st.stop()

# 显示本地模型给出的模块优化建议
fixes_list = analysis.get("resume_fixes", [])
if fixes_list:
    with st.expander("查看主页本地模型给出的模块优化建议", expanded=False):
        for item in fixes_list:
            st.markdown(f"**{item.get('location', '')}**")
            st.text(f"原文：{item.get('before', '')}")
            st.text(f"建议：{item.get('after', '')}")

if not deep:
    if st.button("生成深度精修内容（API）", type="primary"):
        with st.spinner("正在生成深度精修..."):
            try:
                engine = CareerSyncEngine()
                opt = engine.deep_refine_with_api(resume_text, jd_text)
                if "error" in opt:
                    st.error(opt["error"])
                else:
                    deep = opt.get("deep_refinement", {})
                    if "analysis_result" not in st.session_state:
                        st.session_state["analysis_result"] = {}
                    st.session_state["analysis_result"]["deep_refinement"] = deep
                    save_context(
                        resume_text,
                        jd_text,
                        st.session_state["analysis_result"],
                        resume_filename=st.session_state.get("resume_filename", ""),
                        jd_filename=st.session_state.get("jd_filename", ""),
                    )
                    st.rerun()
            except Exception as e:
                st.error(f"生成失败: {e}")
    else:
        st.info("点击按钮后，将使用主页的简历与 JD 文本调用 API。")
        st.stop()

if deep:
    st.markdown("### 深度精修成品")
    for key, title in [
        ("summary_refinement", "个人优势"),
        ("project_refinement", "核心项目"),
        ("experience_refinement", "工作/实习经历"),
    ]:
        text = deep.get(key, "")
        if text:
            st.success(f"**{title}**\n\n{text}")
else:
    st.info("暂无深度精修内容，请检查 .env 中的 DEEPSEEK_API_KEY。")

st.markdown("---")
if st.button("← 返回主页", type="primary", use_container_width=True):
    st.switch_page("app.py")