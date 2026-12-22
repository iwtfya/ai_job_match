import os
import json
import time
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


class CareerSyncEngine:
    """
    CareerSync 双引擎：
    - 本地模型：人岗匹配度、能力雷达图、技能矩阵、学习路径、简历模块优化建议
    - DeepSeek API：深度精修、面试题预测、模拟面试对话
    """

    def __init__(
        self,
        prompt_path="prompts/prompt_template.txt",
        deep_refine_prompt_path="prompts/prompt_deep_refine.txt",
        interview_prompt_path="prompts/prompt_mock_interview.txt",
    ):
        self.prompt_path = prompt_path
        self.deep_refine_prompt_path = deep_refine_prompt_path
        self.interview_prompt_path = interview_prompt_path
        self._local = None
        self._client = None

    @property
    def local(self):
        if self._local is None:
            from local_matcher import LocalCareerMatcher

            self._local = LocalCareerMatcher()
        return self._local

    def _get_api_client(self) -> OpenAI:
        if self._client is not None:
            return self._client
        api_key = os.getenv("DEEPSEEK_API_KEY")
        base_url = os.getenv("BASE_URL", "https://api.deepseek.com")
        if not api_key:
            raise ValueError("❌ 在 .env 中未找到 DEEPSEEK_API_KEY，深度精修与面试预测需要配置密钥。")
        self._client = OpenAI(api_key=api_key, base_url=base_url)
        return self._client

    def _load_template(self, path: str) -> str:
        if not os.path.exists(path):
            raise FileNotFoundError(f"❌ 找不到 Prompt 模板: {path}")
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    def _fill_prompt(self, template: str, resume_text: str, jd_text: str) -> str:
        return template.replace("{{RESUME_TEXT}}", resume_text).replace("{{JD_TEXT}}", jd_text)

    def _parse_json_response(self, raw_content: str) -> dict:
        clean_json = (raw_content or "").strip()
        if clean_json.startswith("```"):
            clean_json = clean_json.split("```")[1]
            if clean_json.startswith("json"):
                clean_json = clean_json[4:]
            clean_json = clean_json.strip()
        return json.loads(clean_json)

    def _call_api_json(self, prompt: str, max_tokens: int = 2000) -> dict:
        client = self._get_api_client()
        response = client.chat.completions.create(
            model="deepseek-chat",
            messages=[
                {
                    "role": "system",
                    "content": "你是求职领域专家。只输出合法 JSON，不要任何多余文字。",
                },
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            max_tokens=max_tokens,
            temperature=0.3,
            stream=False,
        )
        return self._parse_json_response(response.choices[0].message.content)

    # ---------- 本地分析（主页面）----------

    def analyze_resume_vs_jd(self, resume_text: str, jd_text: str) -> dict:
        """
        主页面：本地模型生成匹配度、雷达图、技能、学习路径、简历模块优化建议。
        """
        try:
            local_result = self.local.analyze(resume_text, jd_text)
            local_result["mock_interview"] = []
            local_result["deep_refinement"] = {}
            local_result["_engine"] = "local"
            return local_result
        except Exception as e:
            return {"error": f"本地模型分析失败: {str(e)}。请先运行 python train.py"}

    # ---------- API：深度精修（子页面）----------

    def deep_refine_with_api(self, resume_text: str, jd_text: str) -> dict:
        try:
            template = self._load_template(self.deep_refine_prompt_path)
            prompt = self._fill_prompt(template, resume_text, jd_text)
            data = self._call_api_json(prompt, max_tokens=2000)
            return {"deep_refinement": data.get("deep_refinement", {})}
        except json.JSONDecodeError:
            return {"error": "深度精修返回 JSON 解析失败"}
        except Exception as e:
            return {"error": f"深度精修调用异常: {str(e)}"}

    # 兼容旧调用名
    def optimize_resume_with_api(self, resume_text: str, jd_text: str) -> dict:
        return self.deep_refine_with_api(resume_text, jd_text)

    # ---------- API：面试题预测 ----------

    def predict_interview_with_api(self, resume_text: str, jd_text: str) -> dict:
        try:
            template = self._load_template(self.interview_prompt_path)
            prompt = self._fill_prompt(template, resume_text, jd_text)
            data = self._call_api_json(prompt, max_tokens=1200)
            return {"mock_interview": data.get("mock_interview", [])}
        except json.JSONDecodeError:
            return {"error": "面试预测返回 JSON 解析失败"}
        except Exception as e:
            return {"error": f"面试预测调用异常: {str(e)}"}

    # ---------- API：模拟面试多轮对话 ----------

    def chat_mock_interview(self, messages):
        try:
            client = self._get_api_client()
            response = client.chat.completions.create(
                model="deepseek-chat",
                messages=messages,
                temperature=0.6,
                max_tokens=800,
                stream=False,
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"⚠️ 模拟面试引擎调用异常: {str(e)}"


if __name__ == "__main__":
    print("--- CareerSync 引擎测试 ---")
    engine = CareerSyncEngine()
    test_resume = "熟悉 Python、Flask、MySQL，有后端实习经验。"
    test_jd = "后端开发：Python、Redis、高并发、Docker。"
    print("🔥 本地分析...")
    report = engine.analyze_resume_vs_jd(test_resume, test_jd)
    print(json.dumps(report, indent=2, ensure_ascii=False))