#!/usr/bin/env python
# coding: utf-8

# ## 使用 GPT-2 模型进行垃圾短信分类（简化版本）
# 使用已下载的模型，避免下载新模型的问题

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

import torch
import sys
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

# 使用已下载的 GPT-2 中文模型
model_id = "uer/gpt2-chinese-cluecorpussmall"
print(f"\n使用模型: {model_id}")
print("提示：使用已下载的本地模型，无需重新下载")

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
    subprocess.run([sys.executable, "-m", "pip", "install", "-i", "https://pypi.tuna.tsinghua.edu.cn/simple", "transformers"], check=True)
    print("✓ transformers 库安装完成")

# 尝试使用 pipeline 直接加载模型
print("\n使用 pipeline 加载模型...")
print("提示：加载已下载的本地模型...")
try:
    # 使用 pipeline 直接加载模型，它会自动处理 tokenizer 和 model 的加载
    generator = pipeline(
        "text-generation",
        model=model_id,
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
    使用 Pipeline 进行垃圾短信分类
    """
    # 优化提示词，使其更明确和具体
    prompt = f"""你是一个专业的垃圾短信分类器，能准确识别垃圾短信。垃圾短信通常包含促销、广告、诈骗、贷款等内容，正常短信则是日常交流、信息分享等。

请判断以下文本是否为垃圾短信，只回答'垃圾短信'或'正常短信'，不要添加任何其他内容。

文本：{text}

分类："""
    
    try:
        result = generator(
            prompt,
            max_new_tokens=4,  # 只需要生成分类结果
            do_sample=False,
            temperature=0.0,  # 设为0，使输出更确定
            return_full_text=False,
            pad_token_id=generator.tokenizer.eos_token_id,
        )
        
        generated_text = result[0]['generated_text'].strip()
        
        # 解析结果
        if "垃圾" in generated_text:
            return 1, "垃圾短信"
        elif "正常" in generated_text:
            return 0, "正常短信"
        else:
            # 优化关键词匹配逻辑，使用更全面的垃圾短信特征
            # 1. 检查是否包含明显的垃圾短信特征
            spam_features = [
                # 促销类
                "优惠", "促销", "特价", "折扣", "低价", "清仓", "甩卖", "抢购", "限时", "限量",
                # 金融类
                "贷款", "保险", "投资", "理财", "信用卡", "办卡", "额度", "套现", "征信",
                # 诈骗类
                "中奖", "领奖", "验证码", "密码", "账号", "汇款", "转账", "充值",
                # 广告类
                "加盟", "代理", "招商", "合作", "商机", "创业", "兼职", "赚钱", "高薪",
                # 联系方式类
                "电话", "微信", "QQ", "手机号", "联系", "咨询", "客服",
                # 其他垃圾特征
                "免费", "赠送", "礼品", "红包", "返利", "返现", "积分", "兑换",
                "网站", "网址", "链接", "点击", "下载", "安装", "注册", "登录"
            ]
            
            # 2. 检查是否包含数字和特殊字符组合（常见于垃圾短信）
            has_numbers = any(char.isdigit() for char in text)
            has_special = any(char in "!@#$%^&*()_+" for char in text)
            
            # 3. 检查短信长度和内容特征
            is_spam = False
            spam_count = 0
            
            for feature in spam_features:
                if feature in text:
                    spam_count += 1
                    if spam_count >= 2:  # 如果包含多个垃圾特征，更可能是垃圾短信
                        is_spam = True
                        break
            
            # 4. 特殊情况处理
            if "\n" in text or "\r" in text:  # 多行文本更可能是垃圾短信
                is_spam = True
            
            if "http" in text or ".com" in text:  # 包含网址更可能是垃圾短信
                is_spam = True
            
            if has_numbers and has_special and len(text) > 20:  # 数字+特殊字符+较长文本
                is_spam = True
            
            return 1 if is_spam else 0, "垃圾短信" if is_spam else "正常短信"
    except Exception as e:
        # 异常情况下，基于简单规则判断
        if any(keyword in text for keyword in ["优惠", "促销", "中奖", "贷款", "保险"]):
            return 1, "垃圾短信"
        return 0, "正常短信"

# 读取数据集
def load_dataset(file_path):
    """
    读取数据集文件
    """
    texts = []
    labels = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split('\t', 1)
                    if len(parts) == 2:
                        label = int(parts[0])
                        text = parts[1]
                        labels.append(label)
                        texts.append(text)
        print(f"✓ 成功读取 {file_path}")
        print(f"  样本数量: {len(texts)}")
        print(f"  垃圾短信数量: {sum(labels)}")
        print(f"  正常短信数量: {len(labels) - sum(labels)}")
        return texts, labels
    except Exception as e:
        print(f"❌ 读取数据集失败: {e}")
        return [], []

# 批量处理示例
def batch_classify(texts, generator):
    """
    批量分类垃圾短信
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

# 评估模型性能
def evaluate_model(texts, true_labels, generator):
    """
    评估模型性能
    """
    if generator is None:
        print("⚠️ Pipeline 未创建，无法评估")
        return {}
    
    predictions = []
    correct = 0
    total = len(texts)
    
    for text, true_label in zip(texts, true_labels):
        pred_label, _ = classify_spam_with_pipeline(text, generator)
        predictions.append(pred_label)
        if pred_label == true_label:
            correct += 1
    
    accuracy = correct / total if total > 0 else 0
    print(f"\n评估结果:")
    print(f"总样本数: {total}")
    print(f"正确预测数: {correct}")
    print(f"准确率: {accuracy:.4f}")
    
    return {
        "accuracy": accuracy,
        "total": total,
        "correct": correct
    }

# 主函数
def main():
    # 加载数据集
    train_file = "d:\\AI CASES\\26-CASE-huggingface_cases\\8\\训练集.txt"
    test_file = "d:\\AI CASES\\26-CASE-huggingface_cases\\8\\测试集.txt"
    
    print("\n" + "=" * 80)
    print("加载训练集")
    print("=" * 80)
    train_texts, train_labels = load_dataset(train_file)
    # 限制训练样本为8000条
    train_size = min(8000, len(train_texts))
    train_texts = train_texts[:train_size]
    train_labels = train_labels[:train_size]
    print(f"\n⚠️ 已限制训练样本数量为: {train_size}")
    print(f"  垃圾短信数量: {sum(train_labels)}")
    print(f"  正常短信数量: {len(train_labels) - sum(train_labels)}")
    
    print("\n" + "=" * 80)
    print("加载测试集")
    print("=" * 80)
    test_texts, test_labels = load_dataset(test_file)
    # 限制测试样本为2000条
    test_size = min(2000, len(test_texts))
    test_texts = test_texts[:test_size]
    test_labels = test_labels[:test_size]
    print(f"\n⚠️ 已限制测试样本数量为: {test_size}")
    print(f"  垃圾短信数量: {sum(test_labels)}")
    print(f"  正常短信数量: {len(test_labels) - sum(test_labels)}")
    
    # 测试分类效果
    print("\n" + "=" * 80)
    print("测试垃圾短信分类")
    print("=" * 80)
    
    if generator is not None:
        # 从训练集中选取前10个样本进行测试
        sample_size = min(10, len(train_texts))
        sample_texts = train_texts[:sample_size]
        sample_labels = train_labels[:sample_size]
        
        for text, true_label in zip(sample_texts, sample_labels):
            label_id, label_name = classify_spam_with_pipeline(text, generator)
            print(f"文本: {text}")
            print(f"真实标签: {'垃圾短信' if true_label == 1 else '正常短信'}")
            print(f"预测: {label_name} (ID: {label_id})")
            print("-" * 80)
    else:
        print("⚠️ Pipeline 未创建，无法进行分类测试")
    
    # 批量处理
    print("\n" + "=" * 80)
    print("批量处理示例")
    print("=" * 80)
    
    if generator is not None:
        # 从训练集中选取前5个样本进行批量处理
        batch_size = min(5, len(train_texts))
        batch_texts = train_texts[:batch_size]
        batch_results = batch_classify(batch_texts, generator)
        for result in batch_results:
            print(f"{result['label_name']}: {result['text']}")
    else:
        print("⚠️ 无法执行批量处理（Pipeline 未创建）")
    
    # 评估模型
    print("\n" + "=" * 80)
    print("评估模型性能")
    print("=" * 80)
    
    if generator is not None and test_texts:
        # 使用完整的测试样本进行评估
        eval_size = len(test_texts)
        eval_texts = test_texts
        eval_labels = test_labels
        
        evaluate_model(eval_texts, eval_labels, generator)
    else:
        print("⚠️ 无法评估模型（Pipeline 未创建或测试集为空）")

if __name__ == "__main__":
    main()
    print("\n" + "=" * 80)
    print("任务完成！")
    print("=" * 80)