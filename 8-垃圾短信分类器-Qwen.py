#!/usr/bin/env python
# coding: utf-8

# ## 使用 Qwen 大模型进行垃圾邮件分类（无需微调）
# 使用 HF-Mirror 镜像站加速下载，解决下载慢的问题

import os

# 必须在导入任何huggingface库之前设置环境变量
# 设置环境变量使用 HF-Mirror 镜像站加速下载
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = r"E:\AI CASES\26-CASE-huggingface_cases\models"

# 验证环境变量是否设置成功
print("=" * 80)
print("环境变量检查")
print("=" * 80)
print(f"HF_ENDPOINT: {os.environ.get('HF_ENDPOINT')}")
print(f"HF_HOME: {os.environ.get('HF_HOME')}")
print(f"HUGGINGFACE_HUB_CACHE: {os.environ.get('HUGGINGFACE_HUB_CACHE', '未设置')}")

import sys

# 添加指定的 Python 库路径，确保优先使用
sys.path.insert(0, r"E:\pythonLib\site-packages")

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# 使用更稳定的 Qwen 1.5 模型
model_id = "Qwen/Qwen1.5-0.5B-Instruct"
print(f"\n使用模型: {model_id}")
print("提示：通过 HF-Mirror 镜像站下载，速度可提升 10 倍以上")
print("提示：使用 0.5B 模型，仅需 1GB 存储空间，加载速度更快")

# 检查是否已安装必要的库
print("\n检查依赖库...")
try:
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    print("✓ transformers 库已安装")
    # 打印当前版本
    import transformers
    print(f"  版本: {transformers.__version__}")
except ImportError:
    print("⚠️ transformers 库未安装，正在安装...")
    import subprocess
    subprocess.run([sys.executable, "-m", "pip", "install", "-i", "https://pypi.tuna.tsinghua.edu.cn/simple", "--target=E:\pythonLib\site-packages", "transformers"], check=True)
    print("✓ transformers 库安装完成")

# 尝试使用 pipeline 直接加载模型
print("\n使用 pipeline 加载模型...")
print("提示：首次下载可能需要一些时间，请耐心等待...")
try:
    # 使用 pipeline 直接加载模型，它会自动处理 tokenizer 和 model 的加载
    generator = pipeline(
        "text-generation",
        model=model_id,
        trust_remote_code=True,  # 必须设置为 True 以加载 Qwen 模型的自定义代码
        device="cpu",  # 强制使用 CPU
        max_new_tokens=15,
        do_sample=False,
        temperature=0.1
    )
    print("✓ 模型加载完成")
    print(f"模型信息: {model_id}")
    print(f"Tokenizer 类型: {type(generator.tokenizer).__name__}")
except Exception as e:
    print(f"❌ 模型加载失败: {e}")
    print("提示：请检查网络连接或尝试使用其他模型")
    exit(1)

# 定义分类函数
def classify_spam_with_pipeline(text, generator):
    """
    使用 Pipeline 进行垃圾邮件分类
    """
    prompt = f"""你是一个垃圾邮件分类专家。请判断以下文本是否为垃圾邮件。

文本：{text}

请只回答"垃圾邮件"或"正常邮件"："""
    
    try:
        result = generator(
            prompt,
            max_new_tokens=15,
            do_sample=False,
            temperature=0.1,
            return_full_text=False,
            pad_token_id=generator.tokenizer.eos_token_id,
        )
        
        generated_text = result[0]['generated_text'].strip()
        
        # 解析结果
        generated_text_lower = generated_text.lower()
        if "垃圾" in generated_text or "spam" in generated_text_lower:
            return 1, "垃圾邮件"
        elif "正常" in generated_text or "normal" in generated_text_lower or "非垃圾" in generated_text:
            return 0, "正常邮件"
        else:
            return None, f"未识别: {generated_text}"
    except Exception as e:
        return None, f"错误: {str(e)}"

# 测试分类效果
# 准备测试数据
test_texts = [
    "今晚有空一起吃饭吗？",           # 正常
    "恭喜您获得500万大奖，点击领取",   # 垃圾
    "您的验证码是1234，请勿泄露",      # 正常
    "澳门首家线上赌场上线啦",          # 垃圾
    "项目进度怎么样了？需不需要开会",   # 正常
    "独家内幕消息，股票必涨，加群",     # 垃圾
    "低息贷款，无抵押，秒到账",        # 垃圾
]

print("\n" + "=" * 80)
print("测试垃圾邮件分类")
print("=" * 80)

if generator is not None:
    for text in test_texts:
        label_id, label_name = classify_spam_with_pipeline(text, generator)
        print(f"文本: {text}")
        print(f"预测: {label_name} (ID: {label_id})")
        print("-" * 80)
else:
    print("⚠️ Pipeline 未创建，无法进行分类测试")

# 批量处理示例
def batch_classify(texts, generator):
    """
    批量分类垃圾邮件
    """
    if generator is None:
        print("⚠️ Pipeline 未创建，无法批量处理")
        return []
    
    results = []
    for text in texts:
        label_id, label_name = classify_spam_with_pipeline(text, generator)
        results.append({
            "text": text,
            "label": label_id,
            "label_name": label_name
        })
    return results

# 批量处理
print("\n" + "=" * 80)
print("批量处理示例")
print("=" * 80)

if generator is not None:
    batch_results = batch_classify(test_texts, generator)
    for result in batch_results:
        print(f"{result['label_name']}: {result['text']}")
else:
    print("⚠️ 无法执行批量处理（Pipeline 未创建）")

print("\n" + "=" * 80)
print("任务完成！")
print("=" * 80)

