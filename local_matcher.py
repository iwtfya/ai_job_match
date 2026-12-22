"""
本地人岗匹配打分模块：深度学习 MLP 回归 + 规则特征。
主页面：匹配度、雷达图、技能矩阵、学习路径、简历模块优化建议均走本模块。
训练请运行：python train.py 或 python train_local_model.py
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Any

# 延迟导入，避免未安装 sklearn 时 Streamlit 一启动就崩溃
_np = None
_TfidfVectorizer = None
_cosine_similarity = None


def _ensure_ml_deps():
    global _np, _TfidfVectorizer, _cosine_similarity
    if _np is not None:
        return
    try:
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity
    except ImportError as e:
        raise ImportError(
            "缺少机器学习依赖。请在项目目录运行：python -m pip install -r requirements.txt"
        ) from e
    _np = np
    _TfidfVectorizer = TfidfVectorizer
    _cosine_similarity = cosine_similarity


def _save_pickle(obj, path: Path) -> None:
    with open(path, "wb") as f:
        pickle.dump(obj, f)


def _load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)

ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "models"
DL_MODEL_PATH = MODEL_DIR / "best_model.pth"
TRAINING_PATH = ROOT_DIR / "data" / "training_samples.json"
TRAIN_JSON_PATH = ROOT_DIR / "data" / "train.json"

RULE_FEATURE_DIM = 16
DEFAULT_MAX_TFIDF_EXTRA = 40
DEFAULT_MAX_TFIDF_FEATURES = 256

# 岗位方向词：用于检测跨领域不匹配
ROLE_CLUSTERS: dict[str, list[str]] = {
    "frontend": ["前端", "html", "css", "vue", "react", "ui", "页面", "交互"],
    "backend": ["后端", "java", "python", "go", "spring", "api", "微服务", "接口"],
    "data": ["数据", "sql", "hive", "spark", "flink", "etl", "分析", "tableau"],
    "algo": ["算法", "机器学习", "深度学习", "nlp", "cv", "模型训练"],
    "mobile": ["android", "ios", "swift", "kotlin", "移动端", "app"],
    "ops": ["运维", "devops", "kubernetes", "docker", "监控", "ci/cd"],
    "pm": ["产品", "需求", "原型", "axure", "用户调研"],
    "test": ["测试", "selenium", "jmeter", "自动化测试", "qa"],
}

RADAR_DIMS = ["技术能力", "项目经验", "行业匹配", "学历背景", "软技能", "工具掌握"]

# 技能词表：键为归一化名，值为简历/JD 中可能出现的词
TECH_SKILLS: dict[str, list[str]] = {
    "python": ["python", "django", "flask", "pandas", "fastapi"],
    "java": ["java", "spring", "springboot", "spring boot"],
    "go": ["golang", " go ", "go语言", "微服务"],
    "javascript": ["javascript", "js", "typescript", "ts"],
    "react": ["react"],
    "vue": ["vue", "vue.js", "vuejs"],
    "mysql": ["mysql"],
    "redis": ["redis"],
    "sql": ["sql", "postgresql", "postgres", "数据库"],
    "docker": ["docker", "容器"],
    "kubernetes": ["kubernetes", "k8s"],
    "linux": ["linux"],
    "html": ["html", "css"],
    "node": ["node.js", "nodejs", "node"],
    "kafka": ["kafka"],
    "spark": ["spark", "hadoop", "hive", "flink", "大数据"],
    "machine_learning": ["机器学习", "深度学习", "tensorflow", "pytorch", "sklearn"],
    "frontend": ["前端", "ui", "交互", "页面"],
    "backend": ["后端", "api", "接口"],
    "high_concurrency": ["高并发", "并发", "qps", "性能优化"],
    "monitoring": ["监控", "可观测", "告警", "日志"],
    "cpp": ["c++", "cpp"],
    "mongodb": ["mongodb", "mongo"],
    "elasticsearch": ["elasticsearch", "es搜索"],
    "nginx": ["nginx"],
    "git": ["git", "github", "gitlab"],
    "ci_cd": ["ci/cd", "jenkins", "持续集成", "持续部署"],
    "android": ["android", "kotlin"],
    "ios": ["ios", "swift", "swiftui"],
    "nlp": ["nlp", "自然语言", "bert", "大模型", "llm"],
    "security": ["安全", "渗透", "漏洞", "等保"],
    "product": ["产品经理", "需求文档", "b端", "saas"],
}

SKILL_DISPLAY: dict[str, str] = {
    "python": "Python编程语言",
    "java": "Java编程语言",
    "go": "Go编程语言",
    "javascript": "JavaScript前端开发",
    "react": "React前端框架",
    "vue": "Vue前端框架",
    "mysql": "MySQL关系型数据库",
    "redis": "Redis缓存中间件",
    "sql": "SQL数据库查询能力",
    "docker": "Docker容器化部署",
    "kubernetes": "Kubernetes容器编排",
    "linux": "Linux服务器运维",
    "html": "HTML/CSS页面开发",
    "node": "Node.js后端开发",
    "kafka": "Kafka消息队列",
    "spark": "Spark大数据计算",
    "machine_learning": "机器学习与算法应用",
    "frontend": "前端页面与交互开发",
    "backend": "后端服务与API开发",
    "high_concurrency": "高并发架构与性能优化",
    "monitoring": "服务监控与可观测性建设",
    "cpp": "C++系统级开发",
    "mongodb": "MongoDB文档数据库",
    "elasticsearch": "Elasticsearch搜索引擎",
    "nginx": "Nginx反向代理与负载均衡",
    "git": "Git版本控制与协作",
    "ci_cd": "CI/CD持续集成与部署",
    "android": "Android移动开发",
    "ios": "iOS移动开发",
    "nlp": "NLP与自然语言处理",
    "security": "网络安全与渗透测试",
    "product": "产品规划与需求管理",
}


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower().strip())


def _contains_skill(text: str, keywords: list[str]) -> bool:
    t = _normalize_text(text)
    for kw in keywords:
        k = kw.strip().lower()
        if not k:
            continue
        if k in t:
            return True
    return False


def _detect_skills(text: str) -> set[str]:
    found = set()
    for skill_id, keywords in TECH_SKILLS.items():
        if _contains_skill(text, keywords):
            found.add(skill_id)
    return found


def _token_set(text: str) -> set[str]:
    """中英文混合文本的轻量 token 集合。"""
    t = _normalize_text(text)
    tokens = set(re.findall(r"[\u4e00-\u9fff]{2,}|[a-z0-9+#./]{2,}", t))
    return {x for x in tokens if len(x) >= 2}


def _char_bigram_jaccard(a: str, b: str) -> float:
    def bigrams(s: str) -> set[str]:
        s = re.sub(r"\s+", "", s)
        if len(s) < 2:
            return set()
        return {s[i : i + 2] for i in range(len(s) - 1)}

    ba, bb = bigrams(a), bigrams(b)
    if not ba or not bb:
        return 0.0
    return len(ba & bb) / len(ba | bb)


def _detect_role_clusters(text: str) -> set[str]:
    t = _normalize_text(text)
    found = set()
    for cluster, keywords in ROLE_CLUSTERS.items():
        if any(kw in t for kw in keywords):
            found.add(cluster)
    return found


def _seniority_level(text: str) -> float:
    """0~1：越高表示资历要求/经历越深。"""
    t = text or ""
    if any(k in t for k in ("十年", "8年", "9年", "资深", "专家", "架构师")):
        return 1.0
    if any(k in t for k in ("五年", "5年", "6年", "7年", "高级", "lead")):
        return 0.85
    if any(k in t for k in ("三年", "3年", "4年", "中级")):
        return 0.65
    if any(k in t for k in ("1年", "一年", "2年", "两年", "初级", "junior")):
        return 0.45
    if any(k in t for k in ("实习", "应届", "毕业生", "在校", "入门")):
        return 0.2
    if any(k in t for k in ("工作", "任职", "负责", "项目经验")):
        return 0.55
    return 0.35


class LocalCareerMatcher:
    """本地匹配引擎：PyTorch MLP 回归 + 结构化规则特征。"""

    def __init__(self, model_dir: str | Path | None = None):
        _ensure_ml_deps()
        self.model_dir = Path(model_dir or MODEL_DIR)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self._tfidf = None
        self._dl_model = None
        self._dl_cfg = None
        self._device = "cpu"

    # ---------- 特征工程（训练与推理共用） ----------

    @staticmethod
    def build_features_batch(
        resumes: list[str],
        jds: list[str],
        vectorizer=None,
        fit_vectorizer: bool = False,
        max_tfidf_extra: int = DEFAULT_MAX_TFIDF_EXTRA,
        max_tfidf_features: int = DEFAULT_MAX_TFIDF_FEATURES,
    ):
        """规则特征 + TF-IDF，与 train.py 完全一致。"""
        _ensure_ml_deps()
        matcher = LocalCareerMatcher()
        corpus = [f"{r} {j}" for r, j in zip(resumes, jds)]
        if fit_vectorizer or vectorizer is None:
            vectorizer = _TfidfVectorizer(
                max_features=max_tfidf_features, ngram_range=(1, 2), min_df=1
            )
            vectorizer.fit(corpus)

        rows: list[list[float]] = []
        for resume, jd in zip(resumes, jds):
            cos = float(
                _cosine_similarity(
                    vectorizer.transform([resume]), vectorizer.transform([jd])
                )[0, 0]
            )
            rule = matcher._rule_features(resume, jd, cos)
            extra = vectorizer.transform([f"{resume} {jd}"]).toarray()[0][:max_tfidf_extra]
            rows.append(rule + list(extra))
        return _np.array(rows, dtype=_np.float32), vectorizer

    def _build_feature_matrix(self, pairs: list[tuple[str, str]]):
        if self._tfidf is None:
            raise RuntimeError("TF-IDF 未加载，请先 load_models() 或 train()")
        resumes, jds = zip(*pairs)
        X, _ = self.build_features_batch(
            list(resumes), list(jds), vectorizer=self._tfidf, fit_vectorizer=False
        )
        return X

    def _rule_features(
        self,
        resume: str,
        jd: str,
        cos_sim: float,
        emb_r: Any = None,
        emb_j: Any = None,
    ) -> list[float]:
        r_sk = _detect_skills(resume)
        j_sk = _detect_skills(jd)
        inter = len(r_sk & j_sk)
        jd_only = len(j_sk - r_sk)
        r_only = len(r_sk - j_sk)
        jd_total = max(len(j_sk), 1)
        overlap = inter / jd_total
        r_len = min(len(resume) / 2000, 1.0)
        j_len = min(len(jd) / 1500, 1.0)
        edu = 1.0 if any(k in resume for k in ["本科", "硕士", "博士", "大学", "gpa"]) else 0.3
        intern = 1.0 if any(k in resume for k in ["实习", "工作", "任职", "负责", "项目"]) else 0.4

        r_tok, j_tok = _token_set(resume), _token_set(jd)
        tok_jaccard = len(r_tok & j_tok) / max(len(r_tok | j_tok), 1)
        jd_cov = len(j_tok & r_tok) / max(len(j_tok), 1)
        bigram_j = _char_bigram_jaccard(resume, jd)

        r_roles = _detect_role_clusters(resume)
        j_roles = _detect_role_clusters(jd)
        role_overlap = len(r_roles & j_roles) / max(len(j_roles), 1) if j_roles else 0.5
        role_mismatch = 1.0 if j_roles and r_roles and not (r_roles & j_roles) else 0.0

        r_sen = _seniority_level(resume)
        j_sen = _seniority_level(jd)
        seniority_gap = max(0.0, j_sen - r_sen)

        emb_l1 = 0.0
        if emb_r is not None and emb_j is not None:
            emb_l1 = float(_np.mean(_np.abs(emb_r - emb_j)))

        return [
            cos_sim,
            overlap,
            inter,
            jd_only,
            r_only,
            r_len,
            j_len,
            edu,
            intern,
            tok_jaccard,
            jd_cov,
            bigram_j,
            role_overlap,
            role_mismatch,
            seniority_gap,
            emb_l1,
        ]

    @staticmethod
    def _synthesize_radar_scores(score: float, role: str) -> list[float]:
        base = float(score)
        jitter = [-8, 5, -3, 10, -5, 7] if role == "user" else [5, 8, 3, -5, 6, 4]
        return [float(_np.clip(base + j, 0, 100)) for j in jitter]

    def _interpretable_score(self, resume: str, jd: str, cos_sim: float) -> float:
        """可解释打分公式：不依赖训练集，对新文本更稳定。"""
        r_sk = _detect_skills(resume)
        j_sk = _detect_skills(jd)
        inter = len(r_sk & j_sk)
        jd_only = len(j_sk - r_sk)
        overlap = inter / max(len(j_sk), 1)
        tok_j = len(_token_set(jd) & _token_set(resume)) / max(len(_token_set(jd)), 1)
        bigram_j = _char_bigram_jaccard(resume, jd)

        r_roles = _detect_role_clusters(resume)
        j_roles = _detect_role_clusters(jd)
        role_penalty = 12.0 if j_roles and r_roles and not (r_roles & j_roles) else 0.0

        exp = 1.0 if any(k in resume for k in ("实习", "工作", "任职", "项目", "负责")) else 0.35
        seniority_gap = max(0.0, _seniority_level(jd) - _seniority_level(resume))

        raw = (
            18.0
            + cos_sim * 42.0
            + overlap * 38.0
            + tok_j * 12.0
            + bigram_j * 10.0
            + inter * 6.0
            - jd_only * 3.5
            - role_penalty
            - seniority_gap * 18.0
            + exp * 8.0
        )
        return float(_np.clip(raw, 0, 100))

    def train(self, samples: list[dict] | None = None) -> dict[str, Any]:
        from train import train_local_matcher

        return train_local_matcher(samples)

    def _load_training_samples(self) -> list[dict]:
        merged: dict[str, dict] = {}
        for path in (TRAINING_PATH, TRAIN_JSON_PATH):
            if not path.exists():
                continue
            with open(path, "r", encoding="utf-8") as f:
                items = json.load(f)
            for item in items:
                resume = item.get("resume", "")
                jd = item.get("jd", "")
                if not resume or not jd:
                    continue
                key = resume.strip() + "\n---\n" + jd.strip()
                if key in merged:
                    continue
                row = dict(item)
                if "score" not in row:
                    continue
                if "user_scores" not in row or "jd_scores" not in row:
                    s = float(row["score"])
                    row["user_scores"] = self._synthesize_radar_scores(s, "user")
                    row["jd_scores"] = self._synthesize_radar_scores(s, "jd")
                merged[key] = row
        return list(merged.values())

    def load_models(self) -> bool:
        from dl_core import load_model_bundle

        model_path = self.model_dir / "best_model.pth"
        tfidf_path = self.model_dir / "tfidf.pkl"
        if not model_path.exists() or not tfidf_path.exists():
            return False
        self._dl_model, self._dl_cfg, _ = load_model_bundle(model_path, self._device)
        self._tfidf = _load_pickle(tfidf_path)
        return True

    def ensure_ready(self) -> None:
        if not self.load_models():
            self.train()

    def _predict_dl_score(self, X) -> float:
        from dl_core import predict_scores

        if self._dl_model is None:
            raise RuntimeError("深度学习模型未加载")
        return predict_scores(self._dl_model, X, self._device)[0]

    # ---------- 推理 ----------

    def _rule_radar_scores(self, resume: str, jd: str, cos_sim: float) -> tuple[list[float], list[float]]:
        """按技能覆盖与文本特征生成六维分，保证换文件后雷达图会变化。"""
        r_sk = _detect_skills(resume)
        j_sk = _detect_skills(jd)
        inter = len(r_sk & j_sk)
        jd_n = max(len(j_sk), 1)
        overlap = inter / jd_n
        r_len = min(len(resume) / 1500, 1.0)
        j_len = min(len(jd) / 1200, 1.0)
        edu = 1.0 if any(k in resume for k in ("本科", "硕士", "博士", "大学", "gpa")) else 0.4
        exp = 1.0 if any(k in resume for k in ("实习", "工作", "任职", "项目", "负责")) else 0.35

        user = [
            35 + len(r_sk) * 9 + overlap * 25 + cos_sim * 20,
            30 + exp * 45 + r_len * 20,
            25 + overlap * 35 + j_len * 15,
            40 + edu * 45,
            35 + min(inter, 4) * 10 + cos_sim * 15,
            30 + len(r_sk) * 8 + overlap * 20,
        ]
        jd_req = [
            40 + len(j_sk) * 10,
            35 + ("项目" in jd or "经验" in jd) * 25,
            38 + j_len * 20,
            30 + ("学历" in jd or "本科" in jd) * 30,
            35 + min(len(j_sk), 5) * 8,
            38 + len(j_sk) * 9,
        ]
        user = [float(_np.clip(x, 0, 100)) for x in user]
        jd_req = [float(_np.clip(x, 0, 100)) for x in jd_req]
        return user, jd_req

    def analyze(self, resume_text: str, jd_text: str) -> dict[str, Any]:
        self.ensure_ready()
        resume_text = resume_text or ""
        jd_text = jd_text or ""

        X = self._build_feature_matrix([(resume_text, jd_text)])

        cos_sim = float(X[0][0])

        dl_score = self._predict_dl_score(X)
        rule_score = self._interpretable_score(resume_text, jd_text, cos_sim)
        rule_w = self._dl_cfg.blend_rule_weight if self._dl_cfg else 0.35
        score = float(_np.clip((1.0 - rule_w) * dl_score + rule_w * rule_score, 0, 100))
        # 雷达图六维分：完全按当前简历/JD 文本规则计算，避免 ML 输出几乎不变
        user_scores, jd_scores = self._rule_radar_scores(resume_text, jd_text, cos_sim)

        skill_matrix = self._build_skill_matrix(resume_text, jd_text)
        learning_path = self._build_learning_path(skill_matrix.get("missing_skills", []), score)
        overall = self._build_overall(score, skill_matrix)
        resume_fixes = self._build_resume_fixes(resume_text, jd_text, skill_matrix)

        return {
            "overall_analysis": overall,
            "skill_matrix": skill_matrix,
            "radar_data": {
                "dimensions": RADAR_DIMS,
                "user_scores": [round(x, 1) for x in user_scores[:6]],
                "jd_requirements": [round(x, 1) for x in jd_scores[:6]],
            },
            "learning_path": learning_path,
            "resume_fixes": resume_fixes,
        }

    def _build_skill_matrix(self, resume: str, jd: str) -> dict[str, list[str]]:
        r_sk = _detect_skills(resume)
        j_sk = _detect_skills(jd)
        matched_ids = sorted(r_sk & j_sk)
        missing_ids = sorted(j_sk - r_sk)

        matched = [SKILL_DISPLAY.get(s, s) for s in matched_ids]
        missing = [SKILL_DISPLAY.get(s, s) for s in missing_ids]

        if not matched and r_sk:
            matched = [SKILL_DISPLAY.get(s, s) for s in sorted(r_sk)[:3]]
        if not missing and j_sk - r_sk:
            missing = [SKILL_DISPLAY.get(s, s) for s in sorted(j_sk - r_sk)[:4]]

        if len(matched) < 2:
            matched.extend(["基础编程与工程实践能力", "文档阅读与问题拆解能力"])
            matched = list(dict.fromkeys(matched))[:5]
        if len(missing) < 3:
            extra = [
                "岗位核心框架深度实践",
                "业务场景下的性能优化",
                "跨团队协作与需求落地",
            ]
            for e in extra:
                if e not in missing and e not in matched:
                    missing.append(e)
                if len(missing) >= 4:
                    break

        return {
            "matched_skills": matched[:5],
            "missing_skills": missing[:6],
        }

    def _build_overall(self, score: float, skill_matrix: dict) -> dict[str, Any]:
        score_i = int(round(score))
        if score_i > 85:
            level = "高度匹配"
            summary = "简历与岗位核心要求高度契合，关键技能覆盖较好，建议进入面试环节并针对薄弱项做短期补强。"
        elif score_i > 70:
            level = "基本匹配"
            summary = "满足岗位主要门槛，但在部分核心技能或项目深度上仍有差距，建议按学习路径专项提升后再投递。"
        elif score_i > 50:
            level = "部分匹配"
            summary = "具备一定相关基础，但与 JD 硬性要求存在明显缺口，需优先补齐缺失技能栈与项目证据。"
        else:
            level = "匹配度偏低"
            summary = "当前简历与岗位方向差异较大，建议调整目标岗位或进行系统性技能重建后再申请。"

        missing_n = len(skill_matrix.get("missing_skills", []))
        if missing_n >= 4:
            summary += f" 待提升项较多（约 {missing_n} 项），请优先攻克岗位必需技能。"

        return {"score": score_i, "summary": summary, "match_level": level}

    def _extract_resume_snippets(self, resume: str, max_n: int = 5) -> list[tuple[str, str]]:
        """从简历中提取可优化的原文片段 -> (模块名, 句子)。"""
        section = "通用描述"
        snippets: list[tuple[str, str]] = []
        weak_markers = ("负责", "参与", "协助", "熟悉", "了解", "一些", "较好", "相关", "等工作")

        for raw in resume.replace("\r", "\n").split("\n"):
            line = raw.strip()
            if not line:
                continue
            if any(k in line for k in ("项目", "实习", "工作", "经历", "教育", "技能")):
                if len(line) <= 20:
                    section = line
                    continue
            if 15 <= len(line) <= 280 and (any(m in line for m in weak_markers) or "，" in line):
                snippets.append((section, line))

        if len(snippets) < 2:
            for raw in resume.replace("\r", "\n").split("\n"):
                line = raw.strip()
                if 25 <= len(line) <= 280:
                    snippets.append(("简历正文", line))
                if len(snippets) >= max_n:
                    break
        return snippets[:max_n]

    def _polish_fix_after(self, before: str, skill_hint: str, jd_text: str) -> str:
        verb = "主导" if "负责" in before or "参与" in before else "独立完成"
        metric = "将关键指标提升约30%" if "优化" in before or "提升" in before else "产出可量化业务结果（效率/准确率/规模）"
        jd_kw = ""
        for kw in ("前端", "后端", "数据", "算法", "产品", "运营"):
            if kw in jd_text and kw not in before:
                jd_kw = f"，对齐岗位「{kw}」场景"
                break
        return (
            f"{verb}该项工作：围绕「{skill_hint}」重构表述，采用 STAR 结构写清情境-任务-行动-结果；"
            f"补充{metric}，并体现与 JD 的匹配度{jd_kw}。"
        )

    def _build_resume_fixes(
        self, resume: str, jd_text: str, skill_matrix: dict
    ) -> list[dict[str, str]]:
        missing = skill_matrix.get("missing_skills", [])
        snippets = self._extract_resume_snippets(resume, 5)
        fixes: list[dict[str, str]] = []

        for i, (location, before) in enumerate(snippets[:3]):
            hint = missing[i % len(missing)] if missing else "岗位核心技能"
            fixes.append({
                "location": location if len(location) <= 20 else "项目/经历模块",
                "before": before,
                "after": self._polish_fix_after(before, hint, jd_text),
            })

        if len(fixes) < 2:
            generic = [
                (
                    "个人简介",
                    "具备相关专业背景与项目实践，能快速学习并独立完成任务。",
                ),
                (
                    "项目经历",
                    "参与项目开发，完成需求实现与联调测试。",
                ),
            ]
            for j, (loc, before) in enumerate(generic):
                if len(fixes) >= 3:
                    break
                hint = missing[j % len(missing)] if missing else "岗位核心能力"
                fixes.append({
                    "location": loc,
                    "before": before,
                    "after": self._polish_fix_after(before, hint, jd_text),
                })

        return fixes[:3]

    def _build_learning_path(self, missing_skills: list[str], score: float) -> list[dict[str, str]]:
        phases = [
            ("第一阶段（1-10天）", "夯实基础", "官方文档 + 入门视频"),
            ("第二阶段（11-20天）", "项目实战", "GitHub 开源项目模仿"),
            ("第三阶段（21-30天）", "面试冲刺", "牛客/LeetCode 题单"),
        ]
        path = []
        for i, (phase, default_content, resource) in enumerate(phases):
            if i < len(missing_skills):
                skill = missing_skills[i]
                content = f"针对「{skill}」制定每日学习计划：理论 2h + 实操 3h，完成 1 个小练习。"
            else:
                content = default_content + "：复盘简历项目并补充量化成果描述。"
            if score < 60 and i == 0:
                content = "先补齐岗位必需技能清单，完成 1 个可展示的最小可行项目（MVP）。"
            path.append({"phase": phase, "content": content, "resource": resource})
        return path


def train_and_save() -> dict[str, Any]:
    return LocalCareerMatcher().train()


if __name__ == "__main__":
    print("正在训练 local_matcher 深度学习模型...")
    info = train_and_save()
    print("训练完成:", info)
