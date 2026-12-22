import json
import os
from parser import parse_resume  # 导入 B 同学升级后的全能解析功能
from engine import CareerSyncEngine  # 导入 A 同学的功能

def run_system():
    # 初始化引擎
    engine = CareerSyncEngine()

    print("="*50)
    print("🚀 CareerSync 命令行统一测试版 (支持 PDF/Word/TXT)")
    print("="*50)

    while True:
        # ---------------- 1. 获取【简历】文件 ----------------
        resume_input = input("\n[1/2] 请拖入【简历】文件 (或按回车退出): ").strip()
        if not resume_input:
            print("退出测试。")
            break
        resume_path = resume_input.replace('"', '').replace("'", "")
        
        if not os.path.exists(resume_path):
            print(f"❌ 找不到简历文件: {resume_path}")
            continue

        # ---------------- 2. 获取【岗位JD】文件 ----------------
        jd_input = input("[2/2] 请拖入【岗位JD】文件 (PDF/Word/TXT): ").strip()
        jd_path = jd_input.replace('"', '').replace("'", "")
        
        if not os.path.exists(jd_path):
            print(f"❌ 找不到JD文件: {jd_path}")
            continue

        # ---------------- 3. 统一调用 parser.py 进行解析 ----------------
        print("\n⏳ 正在解析文件...")
        
        # 直接调用 parser.py 的函数，它现在能自动识别后缀并处理 TXT 了
        resume_result = parse_resume(resume_path)
        jd_result = parse_resume(jd_path)

        if resume_result["status"] == "success" and jd_result["status"] == "success":
            resume_text = resume_result["raw_text"]
            jd_text = jd_result["raw_text"]
            
            print(f"✅ 解析成功! (简历字数:{len(resume_text)} | JD字数:{len(jd_text)})")
            print("🧠 本地模型正在分析匹配度...")
            analysis_report = engine.analyze_resume_vs_jd(resume_text, jd_text)
            if "error" not in analysis_report:
                print("（深度精修与面试题请在对应子页面通过云端 AI 生成）")
            
            # 打印结果
            print("\n" + "✨" * 12 + " AI 分析报告 " + "✨" * 12)
            print(json.dumps(analysis_report, indent=2, ensure_ascii=False))
            print("="*50)
        else:
            # 报错提示更具体一点
            if resume_result["status"] != "success":
                print(f"❌ 简历解析失败: {resume_result.get('raw_text', '未知错误')}")
            if jd_result["status"] != "success":
                print(f"❌ JD 解析失败: {jd_result.get('raw_text', '未知错误')}")

if __name__ == "__main__":
    run_system()