import os
import sys
import streamlit as st

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.append(root_dir)

from engine import CareerSyncEngine
from session_persist import get_resume_jd_from_session, sync_to_session_state

st.set_page_config(page_title="AI 预测面试真题库", layout="wide")

st.markdown("""
    <style>
    section[data-testid="stSidebar"] ul { display: none !important; }
    .interview-q-card {
        background-color: #f0f3ff; border: 1px solid #dfe6e9;
        padding: 25px; border-radius: 12px; margin-top: 20px; margin-bottom: 15px;
    }
    .interview-q-title { color: #0984e3; font-weight: bold; font-size: 17px; margin-bottom: 10px; }
    .interview-a-title { color: #00b894; font-weight: bold; font-size: 16px; margin-top: 15px; margin-bottom: 8px; }
    .interview-text { font-size: 15px; color: #2d3436; line-height: 1.7; }
    .chat-msg { padding: 10px 15px; border-radius: 10px; margin-bottom: 10px; max-width: 80%; line-height: 1.6; font-size: 14px; }
    .msg-user { background-color: #e3f2fd; color: #0d47a1; margin-left: auto; border-bottom-right-radius: 2px; }
    .msg-ai { background-color: #f1f8e9; color: #33691e; margin-right: auto; border-bottom-left-radius: 2px; }
    </style>
""", unsafe_allow_html=True)

# 顶部固定返回按钮
col_top_left, col_top_right = st.columns([1, 5])
with col_top_left:
    if st.button("← 返回主页", type="primary"):
        st.switch_page("app.py")

st.title("📻 AI 预测面试真题库")
st.markdown("面试题根据 **主页已分析的简历与 JD** 生成；下方支持模拟追问。")

sync_to_session_state()
resume_text, jd_text = get_resume_jd_from_session()

if "mock_interview_data" not in st.session_state:
    st.session_state.mock_interview_data = []

content_hash = str(hash((resume_text or "") + (jd_text or "")))
if st.session_state.get("content_hash") != content_hash:
    st.session_state.mock_interview_data = []
    st.session_state.content_hash = content_hash

if resume_text and jd_text:
    rname = st.session_state.get("resume_filename", "简历")
    jname = st.session_state.get("jd_filename", "JD")
    st.caption(f"已载入文本：{rname} + {jname}（简历 {len(resume_text)} 字，JD {len(jd_text)} 字）")
else:
    st.warning("未检测到简历/JD 文本。请返回主页上传文件并点击「开始智能分析」。")
    if st.button("返回主页开始分析", type="primary"):
        st.switch_page("app.py")
    st.stop()

if not st.session_state.mock_interview_data:
    if st.button("生成面试预测题（API）", type="primary"):
        with st.spinner("正在预测面试真题..."):
            try:
                engine = CareerSyncEngine()
                data = engine.predict_interview_with_api(resume_text, jd_text)
                if "error" in data:
                    st.error(data["error"])
                else:
                    st.session_state.mock_interview_data = data.get("mock_interview", [])
                    st.rerun()
            except Exception as e:
                st.error(f"生成失败: {e}")
    else:
        st.info("点击上方按钮，将使用主页的简历与 JD 调用 API 生成面试题。")
        st.stop()

questions_data = st.session_state.mock_interview_data
if not questions_data:
    st.warning("API 未返回面试题，请检查 .env 中的 DEEPSEEK_API_KEY 后重试。")
    st.stop()

if "chat_histories" not in st.session_state:
    st.session_state.chat_histories = {}

for idx, item in enumerate(questions_data):
    q_id = f"q{idx}"
    current_q = item.get("question", "")
    intent = item.get("intent", "")
    tips = item.get("answer_tips", "")

    st.markdown(f"""
    <div class="interview-q-card">
        <div class="interview-q-title">❓ {current_q}</div>
        <div class="interview-a-title">🎆 考察意图</div>
        <div class="interview-text">{intent}</div>
        <div class="interview-a-title">💡 参考回答要点</div>
        <div class="interview-text">{tips}</div>
    </div>
    """, unsafe_allow_html=True)

    if q_id not in st.session_state.chat_histories:
        st.session_state.chat_histories[q_id] = []

    with st.container(border=True):
        for msg in st.session_state.chat_histories[q_id]:
            if msg["role"] == "user":
                st.markdown(f'<div class="chat-msg msg-user">👁 **我**：{msg["content"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="chat-msg msg-ai">📻 **AI 面试官**：{msg["content"]}</div>', unsafe_allow_html=True)

        user_input = st.chat_input("输入你的回答...", key=f"input_{q_id}")
        if user_input:
            st.session_state.chat_histories[q_id].append({"role": "user", "content": user_input})
            with st.spinner("AI 面试官正在思考..."):
                try:
                    engine = CareerSyncEngine()
                    prompt = f"""你是专业面试官。题目：{current_q}
候选人回答：{user_input}
请点评或追问，50字内，专业礼貌。"""
                    reply = engine.chat_mock_interview(
                        [
                            {"role": "system", "content": "你是专业AI面试官。"},
                            {"role": "user", "content": prompt},
                        ]
                    )
                except Exception as e:
                    reply = f"连接失败: {e}"
            st.session_state.chat_histories[q_id].append({"role": "assistant", "content": reply})
            st.rerun()

st.markdown("<br>", unsafe_allow_html=True)
if st.button("← 返回主页", type="primary", use_container_width=True):
    st.switch_page("app.py")