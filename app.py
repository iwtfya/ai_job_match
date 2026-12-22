import copy
import streamlit as st
import os
import json
# 1. 导入 B 同学的解析函数
from parser import parse_resume 
# 2. 导入 A 同学的引擎类（勿在模块顶层实例化，避免 Streamlit 热重载沿用旧类）
from engine import CareerSyncEngine
from session_persist import save_context
from radar_plot import render_radar_block


def get_engine():
    """每次分析重新加载 engine / local_matcher，避免热重载后沿用旧逻辑。"""
    import importlib
    import engine as engine_module
    import local_matcher as local_matcher_module

    importlib.reload(local_matcher_module)
    importlib.reload(engine_module)
    return engine_module.CareerSyncEngine()

# --- 黑科技：隐藏侧边栏导航菜单 ---
hide_pages_style = """
    <style>
    /* 隐藏侧边栏里的页面链接 */
    section[data-testid="stSidebar"] ul {
        display: none !important;
    }
    /* 可选：如果你想隐藏那个汉堡菜单图标，取消下面的注释 */
    /*
    button[aria-label="Main menu"] {
        display: none !important;
    }
    */
    </style>
"""
st.markdown(hide_pages_style, unsafe_allow_html=True)

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import time
import random

# ==========================================
# 1. 页面配置
# ==========================================
st.set_page_config(
    page_title="高级 AI 人岗匹配系统",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# 2. 深度定制 CSS (侧边栏 + 主界面六大分区)
# ==========================================
st.markdown("""
    <style>
    /* 全局字体 */
    @import url('https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@400;700&family=Inter:wght@400;600&display=swap');
    body, button, input, div { font-family: 'Inter', 'Noto Serif SC', sans-serif; }

    /* ==========================================
       【侧边栏专属美化 - 你的定制样式】
       ========================================== */
    [data-testid="stSidebar"] {
        background-color: #f8f9fa;
        border-right: 1px solid #e0e0e0;
    }
    /* 强制左对齐 */
    .css-1cpxqw2, .css-146c3p1, .stFileUploader, .stButton {
        text-align: left !important;
    }
    /* 侧边栏标题 */
    .sidebar-title {
        font-family: 'Noto Serif SC', serif;
        font-size: 24px;
        font-weight: 700;
        color: #2d3436;
        margin-bottom: 25px;
        display: flex;
        align-items: center;
        padding-left: 10px;
    }
    .sidebar-title::before {
        content: "⚙️";
        margin-right: 10px;
    }
    /* 上传组件卡片化 */
    .stFileUploader {
        margin-bottom: 20px;
    }
    .stFileUploader > div > div {
        border: none !important;
        padding: 0;
    }
    .upload-label {
        font-size: 14px;
        font-weight: 600;
        color: #2d3436;
        margin-bottom: 8px;
        display: block;
        padding-left: 5px;
    }
    /* 侧边栏按钮渐变 */
    .stButton > button {
        width: 100%;
        background: linear-gradient(90deg, #00b894, #55efc4);
        color: #2d3436;
        font-weight: 700;
        border: none;
        border-radius: 12px;
        height: 50px;
        font-size: 16px;
        box-shadow: 0 4px 15px rgba(0, 184, 148, 0.2);
        transition: all 0.3s ease;
        margin-top: 10px;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 25px rgba(0, 184, 148, 0.3);
        background: linear-gradient(90deg, #00b894, #00cec9);
    }
    /* 分割线 */
    hr {
        border-color: #dfe6e9;
        margin: 30px 0;
    }

    /* ==========================================
       【主界面六大分区样式 - 保持精美设计】
       ========================================== */
    .main { background-color: #f4f6f9; }
    h1, h2, h3 { font-family: 'Noto Serif SC', serif; color: #2d3436; font-weight: 700; }

    /* 1. 核心结论区 */
    .score-card {
        background: linear-gradient(135deg, #6c5ce7, #a29bfe);
        border-radius: 20px;
        padding: 40px;
        text-align: center;
        color: white;
        box-shadow: 0 10px 20px rgba(108, 92, 231, 0.2);
        margin-bottom: 30px;
    }
    .score-value { font-size: 80px; font-weight: bold; margin: 0; line-height: 1; }
    .score-label { font-size: 24px; opacity: 0.9; margin-top: 10px; display: block; }
    .score-tag { background-color: rgba(255,255,255,0.25); padding: 5px 15px; border-radius: 50px; font-size: 16px; font-weight: 600; margin-top: 15px; display: inline-block; }
    .summary-text { font-size: 18px; margin-top: 20px; font-weight: 300; line-height: 1.6; opacity: 0.95; }

    /* 2. 技能对比区 */
    .skill-section { background: white; padding: 30px; border-radius: 15px; box-shadow: 0 5px 15px rgba(0,0,0,0.05); margin-bottom: 30px; }
    .skill-title { font-size: 18px; font-weight: 600; margin-bottom: 15px; border-left: 4px solid #6c5ce7; padding-left: 10px; color: #2d3436; }
    .tag-container { display: flex; flex-wrap: wrap; gap: 10px; }
    .tag { padding: 10px 18px; border-radius: 10px; font-size: 14px; font-weight: 500; line-height: 1.4; white-space: normal; max-width: 100%; }
    .tag-match { background-color: #dfe6e9; color: #2d3436; }
    .tag-miss { background-color: #ffeaa7; color: #d35400; border: 1px solid #fdcb6e; }

    /* 3. 简历优化区 */
    .compare-card { flex: 1; padding: 20px; border-radius: 12px; border: 1px solid #e0e0e0; background-color: #fff; }
    .compare-title { font-size: 16px; font-weight: bold; margin-bottom: 10px; display: block; text-align: center; }
    .card-old { background-color: #f9f9f9; color: #636e72; border-style: dashed; }
    .card-new { background: linear-gradient(to bottom right, #ffffff, #e8f8f5); border: 1px solid #55efc4; position: relative; overflow: hidden; }
    .card-new::after { content: "AI 优化推荐"; position: absolute; top: 0; right: 0; background: #00b894; color: white; font-size: 10px; padding: 4px 8px; border-bottom-left-radius: 10px; }
    .text-content { font-size: 14px; line-height: 1.6; text-align: justify; }

    /* 4. 学习路径 Timeline */
    .timeline { position: relative; padding-left: 30px; margin-top: 20px; border-left: 2px solid #dfe6e9; }
    .timeline-item { margin-bottom: 30px; position: relative; }
    .timeline-dot { position: absolute; left: -39px; top: 0; width: 20px; height: 20px; border-radius: 50%; background: white; border: 4px solid #6c5ce7; z-index: 2; }
    .timeline-content { background: white; padding: 20px; border-radius: 10px; box-shadow: 0 4px 10px rgba(0,0,0,0.03); }
    .timeline-stage { font-weight: bold; color: #6c5ce7; text-transform: uppercase; font-size: 12px; letter-spacing: 1px; margin-bottom: 5px; display: block; }
    .timeline-title { font-size: 16px; font-weight: 600; margin-bottom: 8px; }
    .timeline-desc { font-size: 14px; color: #636e72; margin-bottom: 10px; }

    /* 5. 资源卡片 */
    .resource-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 20px; margin-top: 20px; }
    .resource-card { background: white; padding: 20px; border-radius: 12px; box-shadow: 0 4px 10px rgba(0,0,0,0.05); transition: transform 0.2s; border-top: 4px solid transparent; }
    .resource-card:hover { transform: translateY(-5px); border-top-color: #6c5ce7; }
    .res-type { font-size: 12px; color: #b2bec3; text-transform: uppercase; font-weight: 600; margin-bottom: 5px; display: block; }
    .res-title { font-size: 16px; font-weight: 600; margin-bottom: 10px; color: #2d3436; }
    .res-link { color: #6c5ce7; text-decoration: none; font-size: 14px; font-weight: 600; display: inline-block; margin-top: 10px; }
    .res-link:hover { text-decoration: underline; }

    /* 6. 底部引导区 */
    .bottom-cta { background-color: #2d3436; color: white; padding: 40px; border-radius: 20px; text-align: center; margin-top: 50px; margin-bottom: 20px; box-shadow: 0 10px 30px rgba(0,0,0,0.2); }
    .cta-title { font-size: 24px; font-weight: bold; margin-bottom: 10px; }
    .cta-desc { font-size: 16px; opacity: 0.8; margin-bottom: 25px; }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# 3. 真实数据处理逻辑 (替换掉原来的 mock 函数)
# ==========================================
def _file_fingerprint(resume_file, jd_file) -> str:
    """根据上传文件内容生成指纹，用于判断是否需要重新分析。"""
    import hashlib

    parts = []
    for f in (resume_file, jd_file):
        if f is not None:
            data = f.getvalue()
            parts.append(f"{f.name}:{len(data)}:{hashlib.md5(data).hexdigest()}")
    return "|".join(parts)


def get_text_from_upload(uploaded_file):
    """处理 Streamlit 上传的文件流并提取文本"""
    if uploaded_file is None:
        return ""
    try:
        import uuid

        file_extension = os.path.splitext(uploaded_file.name)[1].lower()
        temp_filename = f"temp_{uuid.uuid4().hex[:8]}_{uploaded_file.name}"
        if not temp_filename.lower().endswith(file_extension):
            temp_filename += file_extension
        with open(temp_filename, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # 调用 B 同学的全能解析逻辑
        result = parse_resume(temp_filename)
        
        # 删掉临时文件
        if os.path.exists(temp_filename):
            os.remove(temp_filename)
            
        if result["status"] == "success":
            return result["raw_text"]
        return ""
    except Exception as e:
        st.error(f"解析出错: {e}")
        return ""


# 纠正 AI 将技术名词字面翻译成中文（如 Python→蟒蛇、Go→走）
_SKILL_LITERAL_FIXES = {
    "蟒蛇": "Python",
    "巨蟒": "Python",
    "python蟒蛇": "Python",
    "走": "Go",
    "去": "Go",
    "红宝石": "Ruby",
    "雨燕": "Swift",
    "铁锈": "Rust",
    "咖啡脚本": "JavaScript",
    "爪哇": "Java",
    "节点": "Node.js",
    "反应": "React",
}

# 展示用：将过短的技术词条扩写为完整中文短语
_SKILL_DISPLAY_EXPAND = {
    "python": "Python编程语言",
    "java": "Java编程语言",
    "go": "Go编程语言",
    "golang": "Go编程语言",
    "javascript": "JavaScript前端开发",
    "typescript": "TypeScript开发能力",
    "c++": "C++编程语言",
    "c#": "C#编程语言",
    "mysql": "MySQL关系型数据库",
    "redis": "Redis缓存中间件",
    "sql": "SQL数据库查询能力",
    "mongodb": "MongoDB文档数据库",
    "postgresql": "PostgreSQL关系型数据库",
    "kafka": "Kafka消息队列",
    "rabbitmq": "RabbitMQ消息队列",
    "docker": "Docker容器化部署",
    "kubernetes": "Kubernetes容器编排",
    "k8s": "Kubernetes容器编排",
    "nginx": "Nginx反向代理与服务部署",
    "react": "React前端框架",
    "vue": "Vue前端框架",
    "spring": "Spring后端框架",
    "springboot": "Spring Boot微服务框架",
    "spring boot": "Spring Boot微服务框架",
    "git": "Git版本控制",
    "linux": "Linux服务器运维",
    "hive": "Hive数据仓库",
    "spark": "Spark大数据计算",
    "hadoop": "Hadoop分布式存储",
    "flink": "Flink实时计算框架",
    "elasticsearch": "Elasticsearch检索引擎",
    "es": "Elasticsearch检索引擎",
    "微服务": "微服务架构设计与实践",
    "高并发": "高并发架构与性能优化",
    "高并发处理": "高并发架构与性能优化",
    "服务监控": "服务监控与可观测性建设",
    "代码优化": "代码性能优化与重构",
    "需求对接": "跨团队需求对接与沟通能力",
    "数据库": "关系型数据库设计与操作",
    "数据库操作": "关系型数据库设计与操作",
}


def _is_descriptive_skill_label(text):
    cn_count = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
    return cn_count >= 4 and len(text) >= 8


def expand_skill_label(label):
    text = str(label).strip()
    if not text or _is_descriptive_skill_label(text):
        return text

    key = text.lower()
    if key in _SKILL_DISPLAY_EXPAND:
        return _SKILL_DISPLAY_EXPAND[key]

    for tech, expanded in sorted(_SKILL_DISPLAY_EXPAND.items(), key=lambda x: -len(x[0])):
        if len(tech) <= 2:
            continue
        if key == tech or key.startswith(tech + " ") or key.endswith(" " + tech):
            return expanded

    if key.replace(" ", "").isascii() and len(text) <= 12:
        return f"{text}相关技术能力"
    if len(text) <= 4 and any("\u4e00" <= c <= "\u9fff" for c in text):
        return f"{text}能力培养与提升"
    return text


def normalize_skill_label(label):
    if label is None:
        return ""
    text = str(label).strip()
    if not text:
        return ""
    if text in _SKILL_LITERAL_FIXES:
        return _SKILL_LITERAL_FIXES[text]
    lower = text.lower()
    if lower in _SKILL_LITERAL_FIXES:
        return _SKILL_LITERAL_FIXES[lower]
    for bad, good in _SKILL_LITERAL_FIXES.items():
        if len(bad) >= 2 and bad in text:
            text = text.replace(bad, good)
    return text


def normalize_skill_list(skills):
    if not isinstance(skills, list):
        return []
    seen = set()
    out = []
    for item in skills:
        fixed = expand_skill_label(normalize_skill_label(item))
        if fixed and fixed not in seen:
            seen.add(fixed)
            out.append(fixed)
    return out


# ==========================================
# 4. 侧边栏配置 (已替换为你要求的样式结构)
# ==========================================
with st.sidebar:
    # 使用 HTML 标签来应用自定义的 .sidebar-title 样式
    st.markdown('<div class="sidebar-title">控制面板</div>', unsafe_allow_html=True)

    # 使用 HTML 标签来应用自定义的 .upload-label 样式
    st.markdown('<span class="upload-label">📄 上传候选人简历</span>', unsafe_allow_html=True)
    resume_file = st.file_uploader("", type=['pdf', 'docx', 'txt'], key="resume")

    st.markdown('<span class="upload-label">📝 上传职位描述 (JD)</span>', unsafe_allow_html=True)
    jd_file = st.file_uploader("", type=['pdf', 'docx', 'txt'], key="jd")
    st.markdown("<hr>", unsafe_allow_html=True)

    # 分析按钮
    analyze_btn = st.button("🚀 开始智能分析", type="primary")

# ==========================================
# 5. 主界面逻辑 (保持六大分区精美设计不变)
# ==========================================
def main():
    if "show_analysis" not in st.session_state:
        st.session_state["show_analysis"] = False
        st.session_state["display_result"] = None

    st.markdown("<h1 style='text-align: center; margin-bottom: 10px;'>💼 智能人岗匹配与职业发展规划</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: #636e72; margin-bottom: 40px;'>基于本地模型和大语言模型的深度简历诊断与成长路径生成系统</p>", unsafe_allow_html=True)

    current_fp = _file_fingerprint(resume_file, jd_file)
    analyzed_fp = st.session_state.get("analyzed_fingerprint", "")
    files_changed = bool(current_fp) and analyzed_fp and current_fp != analyzed_fp

    # 仅换文件、未点分析时清空；点分析的同一次运行不清空
    if files_changed and not analyze_btn:
        st.session_state["show_analysis"] = False
        st.session_state["display_result"] = None

    if analyze_btn:
        if resume_file is None or jd_file is None:
            st.error("❌ 请同时上传简历和职位描述文件！")
            return
        resume_text = get_text_from_upload(resume_file)
        jd_text = get_text_from_upload(jd_file)
        if not resume_text or not jd_text:
            st.error("❌ 无法提取文件内容，请检查文件格式。")
            return

        sync_engine = get_engine()
        with st.spinner("🧠 本地模型正在分析人岗匹配度、能力画像与简历优化建议..."):
            result = sync_engine.analyze_resume_vs_jd(resume_text, jd_text)

        fp = _file_fingerprint(resume_file, jd_file)
        result_copy = copy.deepcopy(result)
        if isinstance(result_copy, dict):
            result_copy["deep_refinement"] = {}

        st.session_state["resume_text"] = resume_text
        st.session_state["jd_text"] = jd_text
        st.session_state["analysis_result"] = result_copy
        st.session_state["display_result"] = result_copy
        st.session_state["show_analysis"] = True
        st.session_state["analyzed_fingerprint"] = fp
        st.session_state["resume_filename"] = resume_file.name if resume_file else ""
        st.session_state["jd_filename"] = jd_file.name if jd_file else ""
        st.session_state["mock_interview_data"] = []
        st.session_state["content_hash"] = str(hash(resume_text + jd_text))
        st.session_state["radar_version"] = st.session_state.get("radar_version", 0) + 1
        rd = result_copy.get("radar_data") or {}
        st.session_state["radar_data_sig"] = str(
            hash(
                (
                    tuple(rd.get("user_scores") or []),
                    tuple(rd.get("jd_requirements") or []),
                )
            )
        )
        save_context(
            resume_text,
            jd_text,
            result_copy,
            resume_filename=st.session_state["resume_filename"],
            jd_filename=st.session_state["jd_filename"],
            file_fingerprint=fp,
        )
        st.rerun()

    # 未点击分析：不展示任何上次结果（含磁盘缓存）
    if not st.session_state.get("show_analysis") or not st.session_state.get("display_result"):
        st.markdown(
            "<div style='text-align: center; padding: 50px; color: #636e72;'>"
            "<h3>👈 请在左侧上传简历与 JD，并点击「开始智能分析」</h3>"
            "<p style='margin-top:12px;font-size:14px;'>上传或更换文件后不会自动刷新，仅点击按钮后才会生成结果</p></div>",
            unsafe_allow_html=True,
        )
        if files_changed:
            st.warning("已更换文件，请重新点击 **「开始智能分析」** 后页面才会更新。")
        return

    result = st.session_state["display_result"]
    if not result:
        return

    if "error" in result:
        st.error(f"分析失败: {result['error']}")
        return
    # ==============================
    # 分区 1：核心结论渲染 (根据真实 JSON 字段名提取)
    # ==============================
    # 注意：这里需要根据你 C 同学写的 Prompt 里的键名来拿数据
    overall = result.get("overall_analysis", {})
    match_score = overall.get("score", 0)
    summary_text = overall.get(
        "summary",
        "本地模型已完成人岗匹配评估，请结合下方技能透视与雷达图查看详情。",
    )
    match_level = overall.get("match_level", "")
    if match_score > 85:
        grad_color = "linear-gradient(135deg, #00b894, #55efc4)"
        tag_text = f"🎉 {match_level or '完美匹配'}"
    elif match_score > 70:
        grad_color = "linear-gradient(135deg, #0984e3, #74b9ff)"
        tag_text = f"👍 {match_level or '高度匹配'}"
    else:
        grad_color = "linear-gradient(135deg, #e17055, #fab1a0)"
        tag_text = f"⚠️ {match_level or '存在差距'}"

    st.markdown(f"""
    <div class="score-card" style="background: {grad_color}">
        <div class="score-value">{match_score}%</div>
        <span class="score-label">人岗匹配度</span>
        <div class="score-tag">{tag_text}</div>
        <div class="summary-text">{summary_text}</div>
    </div>
    """, unsafe_allow_html=True)

    # ==============================
    # 分区 2：技能匹配对比区 (适配真实 AI 字段)
    # ==============================
    st.markdown("### 📊 技能匹配深度透视")
    
    # 获取真实数据
    skill_matrix = result.get("skill_matrix", {})
    matched_skills = normalize_skill_list(skill_matrix.get("matched_skills", []))
    missing_skills = normalize_skill_list(skill_matrix.get("missing_skills", []))

    c1, c2 = st.columns([1, 1.5])
    with c1:
        st.markdown('<div class="skill-section"><div class="skill-title">✅ 已匹配技能</div>', unsafe_allow_html=True)
        st.markdown('<div class="tag-container">', unsafe_allow_html=True)
        # 修改点：直接循环已匹配的列表
        if not matched_skills:
            st.write("暂无匹配技能信息")
        for skill in matched_skills:
            st.markdown(f'<span class="tag tag-match">{skill}</span>', unsafe_allow_html=True)
        st.markdown('</div></div>', unsafe_allow_html=True)
    
    with c2:
        st.markdown('<div class="skill-section"><div class="skill-title" style="border-color: #e17055;">⚠️ 待提升核心技能</div>', unsafe_allow_html=True)
        st.markdown('<div class="tag-container">', unsafe_allow_html=True)
        # 修改点：直接循环缺失技能的列表
        if not missing_skills:
            st.write("核心技能基本满足")
        for skill in missing_skills:
            st.markdown(f'<span class="tag tag-miss">{skill}</span>', unsafe_allow_html=True)
        st.markdown('</div></div>', unsafe_allow_html=True)
       # ==============================
    st.markdown("#### 维度匹配能力画像")
    radar_key = (
        f"radar_v{st.session_state.get('radar_version', 0)}_"
        f"{st.session_state.get('radar_data_sig', '0')}_"
        f"{st.session_state.get('analyzed_fingerprint', 'na')[:24]}"
    )
    render_radar_block(
        result.get("radar_data", {}),
        chart_key=radar_key,
        resume_name=st.session_state.get("resume_filename", ""),
        jd_name=st.session_state.get("jd_filename", ""),
    )

    # 分区 3：简历优化建议区 (适配 resume_fixes)
    # ==============================
    st.markdown("### ✍️ 简历模块优化建议")
    st.markdown("针对职位描述，本地模型生成的修改方案（支持 STAR 法则）：")
    
    # 修改点：将 optimization 换成 resume_fixes
    fixes_list = result.get("resume_fixes", [])
    
    if not fixes_list:
        st.info("简历表现良好，暂无特定模块的修改建议。")
    
    for item in fixes_list:
        # 显示修改的模块位置
        st.markdown(f"**📍 {item.get('location', '简历模块')}**")
        c_old, c_new = st.columns(2)
        with c_old:
            # 修改点：将 before 对应到 AI 返回的字段
            st.markdown(f"""
                <div class="compare-card card-old" style="background-color: #f9f9f9; border: 1px dashed #636e72; padding: 15px; border-radius: 10px; height: 100%;">
                    <span style="font-size: 14px; font-weight: bold; color: #636e72; display: block; margin-bottom: 10px;">修改前 (原话摘录)</span>
                    <div style="font-size: 13px; color: #636e72; line-height: 1.6;">{item.get('before', '未提取到原话')}</div>
                </div>
            """, unsafe_allow_html=True)
        with c_new:
            # 修改点：将 after 对应到 AI 返回的字段
            st.markdown(f"""
                <div class="compare-card card-new" style="background: linear-gradient(to bottom right, #ffffff, #e8f8f5); border: 1px solid #55efc4; padding: 15px; border-radius: 10px; height: 100%; position: relative;">
                    <span style="font-size: 14px; font-weight: bold; color: #00b894; display: block; margin-bottom: 10px;">优化后（本地模型建议）</span>
                    <div style="font-size: 13px; color: #2d3436; line-height: 1.6;">{item.get('after', '未生成建议')}</div>
                </div>
            """, unsafe_allow_html=True)
        st.markdown("<br/>", unsafe_allow_html=True)

    # ==============================
    # 分区 4：专属学习路径区 (修复 KeyError)
    # ==============================
    with st.expander("🚀 点击查看：30天专属技能进阶计划", expanded=True):
        path_list = result.get("learning_path", [])
        if not path_list:
            st.write("AI 暂未生成具体的学习计划。")
        else:
            st.markdown('<div class="timeline">', unsafe_allow_html=True)
            for step in path_list:
                # 💡 注意：这里使用 .get('phase') 匹配你的 Prompt 模板
                phase_text = step.get('phase', '阶段') 
                content_text = step.get('content', '内容加载中...')
                resource_text = step.get('resource', '搜索相关文档')
                
                st.markdown(f"""
                <div class="timeline-item">
                    <div class="timeline-dot"></div>
                    <div class="timeline-content" style="background: white; padding: 20px; border-radius: 10px; box-shadow: 0 4px 10px rgba(0,0,0,0.03);">
                        <span style="font-weight: bold; color: #6c5ce7; text-transform: uppercase; font-size: 12px; letter-spacing: 1px; margin-bottom: 5px; display: block;">{phase_text}</span>
                        <div style="font-size: 16px; font-weight: 600; margin-bottom: 8px;">{content_text}</div>
                        <div style="font-size:12px; color:#6c5ce7; font-weight:600;">🎯 推荐资源: {resource_text}</div>
                    </div>
                </div>""", unsafe_allow_html=True)
            st.markdown('</div>', unsafe_allow_html=True)
    
    # ==============================
    # 分区 5：精选资源直达区 (保持原样)
    # ==============================
    st.markdown("### 📚 精选学习资源直达")
    st.markdown('<div class="resource-grid">', unsafe_allow_html=True)

    resources = [
        {"type": "视频课程", "title": "Python 数据分析实战", "platform": "Coursera", "url": "https://www.coursera.org"},
        {"type": "官方文档", "title": "Pandas 官方用户指南", "platform": "Pandas.pydata", "url": "https://pandas.pydata.org/docs/"},
        {"type": "实战项目", "title": "电商用户行为分析", "platform": "GitHub", "url": "https://github.com"},
        {"type": "面试题库", "title": "2024 数据岗面经汇总", "platform": "牛客网", "url": "https://www.nowcoder.com"}
    ]

    for res in resources:
        st.markdown(f"""
        <div class="resource-card">
            <span class="res-type">{res['platform']}</span>
            <div class="res-title">{res['title']}</div>
        </div>
        """, unsafe_allow_html=True)
        st.link_button("立即访问 →", res['url'], use_container_width=True, key=f"res_btn_{res['title']}")

    st.markdown('</div>', unsafe_allow_html=True)

    # ==============================
    # 分区 6：更多帮助引导区 (已更新为隐藏侧边栏的跳转)
    # ==============================
    st.markdown("""
    <style>
    /* 底部引导区深色卡片 */
    .bottom-cta { 
        background-color: #2d3436; 
        color: white; 
        padding: 40px; 
        border-radius: 20px; 
        text-align: center; 
        margin-top: 50px; 
        margin-bottom: 20px; 
        box-shadow: 0 10px 30px rgba(0,0,0,0.2); 
    }
    .cta-title { font-size: 24px; font-weight: bold; margin-bottom: 10px; }
    .cta-desc { font-size: 16px; opacity: 0.8; margin-bottom: 25px; }

    /* 按钮样式 */
    /* 绿色渐变按钮 */
    div[data-testid="column"] button[kind="secondary"][data-testid="baseButton-secondary"][aria-label="📝 深度优化简历"] {
        background: linear-gradient(90deg, #2ecc71 0%, #27ae60 100%);
        color: white;
        border: none;
        font-weight: bold;
        height: 50px;
        border-radius: 12px;
        transition: transform 0.2s;
    }
    div[data-testid="column"] button[kind="secondary"][data-testid="baseButton-secondary"][aria-label="📝 深度优化简历"]:hover {
        transform: scale(1.05);
        box-shadow: 0 5px 15px rgba(46, 204, 113, 0.4);
    }
    
    /* 蓝色渐变按钮 */
    div[data-testid="column"] button[kind="secondary"][data-testid="baseButton-secondary"][aria-label="🤖 AI 预测面试真题库"] {
        background: linear-gradient(90deg, #0984e3 0%, #74b9ff 100%);
        color: white;
        border: none;
        font-weight: bold;
        height: 50px;
        border-radius: 12px;
        transition: transform 0.2s;
    }
    div[data-testid="column"] button[kind="secondary"][data-testid="baseButton-secondary"][aria-label="🤖 AI 预测面试真题库"]:hover {
        transform: scale(1.05);
        box-shadow: 0 5px 15px rgba(9, 132, 227, 0.4);
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="bottom-cta">
        <div class="cta-title">需要更深度的帮助吗？</div>
        <div class="cta-desc">我们的专家团队与AI模型可以为你提供 1对1 简历精修及独家面试预测</div>
    </div>
    """, unsafe_allow_html=True)

    # 将原来的三列布局改为两列
    c_act1, c_act2 = st.columns(2, gap="large")
    with c_act1:
        if st.button("📝 深度优化简历", use_container_width=True, key="act_btn_1"):
            st.switch_page("pages/1_简历精细修改.py")
    with c_act2:
        if st.button("🤖 AI 预测面试真题库", use_container_width=True, key="act_btn_4"):
            st.switch_page("pages/2_AI预测面试.py")

if __name__ == "__main__":
    main()

