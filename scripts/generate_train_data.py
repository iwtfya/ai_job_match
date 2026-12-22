"""生成平衡的人岗匹配训练集 data/train.json。"""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "train.json"
SEED_PATH = ROOT / "data" / "training_samples.json"

LANGS = ["Python", "Java", "Go", "JavaScript", "C++", "SQL"]
FWS = ["Django", "Spring Boot", "Vue", "React", "Flask", "Node.js"]
DBS = ["MySQL", "Redis", "PostgreSQL", "MongoDB"]
TOOLS = ["Docker", "Kubernetes", "Git", "Linux", "Kafka"]
ROLES = ["后端开发", "前端开发", "数据工程师", "测试开发", "算法工程师"]
PROJS = ["电商系统", "数据中台", "推荐系统", "OA系统", "监控平台"]


def score_to_label(score: int) -> int:
    if score > 85:
        return 3
    if score > 70:
        return 2
    if score > 50:
        return 1
    return 0


def _radar_from_score(score: int, rng: random.Random) -> tuple[list[int], list[int]]:
    us = [max(20, min(95, score + rng.randint(-12, 8))) for _ in range(6)]
    js = [max(30, min(98, score + rng.randint(-5, 12))) for _ in range(6)]
    return us, js


def make_high_match(rng: random.Random) -> dict:
    lang = rng.choice(LANGS)
    fw = rng.choice(FWS)
    db = rng.choice(DBS)
    tool = rng.choice(TOOLS)
    role = rng.choice(ROLES)
    proj = rng.choice(PROJS)
    resume = (
        f"精通{lang}、{fw}，熟悉{db}与{tool}，{role}三年经验，"
        f"负责{proj}核心模块开发与性能优化。"
    )
    jd = f"{role}：精通{lang}，熟悉{fw}、{db}、{tool}，有{proj}相关经验者优先。"
    score = rng.randint(86, 93)
    us, js = _radar_from_score(score, rng)
    return {"resume": resume, "jd": jd, "score": score, "label": score_to_label(score), "user_scores": us, "jd_scores": js}


def make_basic_match(rng: random.Random) -> dict:
    lang = rng.choice(LANGS)
    fw = rng.choice(FWS)
    db = rng.choice(DBS)
    resume = f"熟悉{lang}、{fw}，掌握{db}，有实习与项目经验，能独立完成功能开发。"
    jd = f"要求{lang}与{fw}，熟悉{db}，了解{rng.choice(TOOLS)}，{rng.choice(['1年以上', '相关'])}经验。"
    score = rng.randint(72, 84)
    us, js = _radar_from_score(score, rng)
    return {"resume": resume, "jd": jd, "score": score, "label": score_to_label(score), "user_scores": us, "jd_scores": js}


def make_partial_match(rng: random.Random) -> dict:
    lang = rng.choice(LANGS)
    resume = f"计算机本科，学过{lang}与{rng.choice(LANGS)}，有课程项目，缺少部分框架经验。"
    jd = (
        f"{rng.choice(ROLES)}：精通{lang}，掌握{rng.choice(FWS)}、{rng.choice(DBS)}、"
        f"{rng.choice(TOOLS)}，有完整项目经验。"
    )
    score = rng.randint(52, 68)
    us, js = _radar_from_score(score, rng)
    return {"resume": resume, "jd": jd, "score": score, "label": score_to_label(score), "user_scores": us, "jd_scores": js}


def make_low_match(rng: random.Random) -> dict:
    resume = rng.choice([
        "运营专员，公众号文案策划，粉丝增长与活动策划，无编程背景。",
        "产品经理，Axure 原型，用户调研，跨部门协调，无开发经验。",
        "行政助理，日常事务处理，会议安排，办公软件熟练。",
    ])
    jd = rng.choice([
        f"Python 后端：Django/Flask，{rng.choice(DBS)}，{rng.choice(TOOLS)}，高并发。",
        f"Java 开发：Spring Boot，微服务，{rng.choice(DBS)}，Kafka。",
        f"数据工程师：{rng.choice(['Spark', 'Flink'])}，Hive，ETL，数据建模。",
    ])
    score = rng.randint(18, 45)
    us, js = _radar_from_score(score, rng)
    return {"resume": resume, "jd": jd, "score": score, "label": score_to_label(score), "user_scores": us, "jd_scores": js}


def make_cross_role(rng: random.Random) -> dict:
    pairs = [
        (
            "Java Spring Boot 微服务 Kafka Redis 三年后端开发。",
            "前端工程师：Vue React HTML CSS 页面交互与性能优化。",
        ),
        (
            "Vue React TypeScript 前端组件化与工程化实践。",
            "Go 后端：gRPC 微服务 Kubernetes 云原生高并发。",
        ),
        (
            "Android Kotlin Jetpack 移动应用开发。",
            "iOS 开发：Swift SwiftUI App Store 上架经验。",
        ),
        (
            "Hive Spark 数据仓库 ETL 离线计算。",
            "测试开发：Selenium JMeter 自动化与性能测试。",
        ),
    ]
    resume, jd = rng.choice(pairs)
    score = rng.randint(22, 48)
    us, js = _radar_from_score(score, rng)
    return {"resume": resume, "jd": jd, "score": score, "label": score_to_label(score), "user_scores": us, "jd_scores": js}


def load_seed_samples() -> list[dict]:
    if not SEED_PATH.exists():
        return []
    raw = json.loads(SEED_PATH.read_text(encoding="utf-8"))
    out = []
    for item in raw:
        row = dict(item)
        if "label" not in row:
            row["label"] = score_to_label(int(row["score"]))
        out.append(row)
    return out


def main():
    rng = random.Random(42)
    per_class = 50
    makers = {
        3: make_high_match,
        2: make_basic_match,
        1: make_partial_match,
        0: lambda r: make_low_match(r) if r.random() < 0.6 else make_cross_role(r),
    }

    generated: list[dict] = []
    for label, maker in makers.items():
        for _ in range(per_class):
            item = maker(rng)
            item["label"] = label
            generated.append(item)

    rng.shuffle(generated)
    seed = load_seed_samples()
    all_data = seed + generated

    seen: set[str] = set()
    deduped = []
    for item in all_data:
        key = item["resume"].strip() + "\n---\n" + item["jd"].strip()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)

    OUT.write_text(json.dumps(deduped, ensure_ascii=False, indent=2), encoding="utf-8")
    from collections import Counter
    dist = Counter(d["label"] for d in deduped)
    print(f"已写入 {len(deduped)} 条 -> {OUT}")
    print("类别分布:", dict(sorted(dist.items())))


if __name__ == "__main__":
    main()
