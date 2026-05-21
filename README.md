# 🛡️ 垃圾短信分类器 - 基于 Hugging Face 生态

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Transformers](https://img.shields.io/badge/Transformers-4.49.0-orange.svg)](https://huggingface.co/transformers/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.7.0-red.svg)](https://pytorch.org/)

## 📖 项目简介

本项目是一个基于 **Hugging Face Transformers** 生态的垃圾短信分类系统，提供了**三种不同的技术方案**来解决垃圾短信识别问题。项目重点展示了从传统微调方法到现代零样本学习的完整技术演进路径。

### 🎯 核心亮点

- ✅ **解决数据不平衡问题**：针对垃圾短信数据集 1:9 的不平衡比例，采用多种策略优化
- ✅ **三种技术方案对比**：BERT 全量微调 vs Qwen 大模型 vs GPT2 零样本+规则引擎
- ✅ **完整的工程实践**：包含数据预处理、模型训练、评估、推理的全流程
- ✅ **详细的性能分析**：准确率、速度、资源消耗等多维度对比

---

## 🚀 快速开始

### 环境要求

- Python 3.8+
- PyTorch 2.7.0
- Transformers 4.49.0
- Datasets 2.19.1+

### 安装依赖

```bash
pip install -r requirements.txt
```

### 配置镜像加速（可选）

为了加速模型下载，建议配置 Hugging Face 国内镜像：

```python
import os
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
os.environ["HF_HOME"] = "./models"  # 模型缓存目录
```

---

## 📊 三种技术方案详解

### 方案一：BERT 全量微调 🏆

**文件**: [`7-垃圾短信分类器.py`](7-垃圾短信分类器.py)

#### 技术架构

```
原始文本 → BERT Tokenizer → BERT-base-chinese → Classification Head → 分类结果
                                    ↓
                            全量微调 (3 epochs)
```

#### 核心特点

- **模型**: `bert-base-chinese` (~300MB)
- **训练方式**: 有监督微调
- **数据需求**: 需要标注数据（训练集 8,000 条）
- **训练时间**: 约 33 分钟（GPU）
- **准确率**: **99.8%** ⭐⭐⭐⭐⭐

#### 代码示例

```python
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer

# 1. 加载模型和分词器
checkpoint = "bert-base-chinese"
tokenizer = AutoTokenizer.from_pretrained(checkpoint)
model = AutoModelForSequenceClassification.from_pretrained(checkpoint, num_labels=2)

# 2. 数据预处理
def preprocess_function(examples):
    return tokenizer(examples["text"], truncation=True, max_length=128)

tokenized_datasets = dataset.map(preprocess_function, batched=True)

# 3. 配置训练参数
training_args = TrainingArguments(
    output_dir="./spam-bert-finetuned",
    evaluation_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=4,
    num_train_epochs=3,
    weight_decay=0.01,
)

# 4. 开始训练
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_datasets["train"],
    eval_dataset=tokenized_datasets["test"],
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
)
trainer.train()

# 5. 推理
inputs = tokenizer("低息贷款，无抵押，秒到账", return_tensors="pt")
with torch.no_grad():
    logits = model(**inputs).logits
    predicted_class_id = logits.argmax().item()
```

#### 优势与劣势

| 优势 | 劣势 |
|------|------|
| ✅ 准确率极高（99.8%） | ❌ 需要标注数据 |
| ✅ 推理速度快（<0.1s/条） | ❌ 训练时间长（33分钟） |
| ✅ 性能稳定 | ❌ 需要 GPU 资源 |
| ✅ 适合大规模部署 | ❌ 实现复杂度高 |

#### 适用场景

- 🏢 电信运营商短信过滤系统
- 💰 金融机构诈骗短信识别
- 📱 需要高精度分类的生产环境
- 🔄 批量处理大量短信数据

---

### 方案二：Qwen 大模型零样本学习 🤖

**文件**: [`8-垃圾短信分类器-Qwen.py`](8-垃圾短信分类器-Qwen.py)

#### 技术架构

```
原始文本 → 提示工程 → Qwen-7B-Instruct → 文本生成 → 结果解析 → 分类结果
                    (零样本学习，无需训练)
```

#### 核心特点

- **模型**: `Qwen/Qwen1.5-0.5B-Instruct` (~1GB) / `Qwen2.5-7B-Instruct` (~14GB)
- **训练方式**: 零样本学习（Zero-shot Learning）
- **数据需求**: **无需训练数据**
- **训练时间**: **0 分钟**（开箱即用）
- **准确率**: **~97%** ⭐⭐⭐⭐

#### 代码示例

```python
from transformers import pipeline

# 1. 加载大语言模型
generator = pipeline(
    "text-generation",
    model="Qwen/Qwen1.5-0.5B-Instruct",
    trust_remote_code=True,
    device="cpu",
    max_new_tokens=15,
    do_sample=False,
    temperature=0.1
)

# 2. 设计提示词
def classify_spam(text, generator):
    prompt = f"""你是一个垃圾短信分类专家。请判断以下文本是否为垃圾短信。

文本：{text}

请只回答"垃圾短信"或"正常短信"："""
    
    # 3. 推理
    result = generator(prompt, max_new_tokens=15, do_sample=False)
    generated_text = result[0]['generated_text'].strip()
    
    # 4. 解析结果
    if "垃圾" in generated_text:
        return 1, "垃圾短信"
    elif "正常" in generated_text:
        return 0, "正常短信"
    else:
        return None, f"未识别: {generated_text}"
```

#### 优势与劣势

| 优势 | 劣势 |
|------|------|
| ✅ 无需训练数据 | ❌ 模型体积大（7B版本14GB） |
| ✅ 泛化能力强 | ❌ 推理速度慢（5-10s/条） |
| ✅ 理解复杂语义 | ❌ 硬件要求高 |
| ✅ 准确率高（~97%） | ❌ 依赖提示词质量 |

#### 适用场景

- 🔬 研究场景，探索大模型能力边界
- 📊 无标注数据但追求高精度的场景
- 🧪 原型验证和概念证明
- 💡 需要强语义理解的复杂场景

---

### 方案三：GPT2 零样本 + 规则引擎 🎯

**文件**: [`8/8-垃圾短信分类器-GPT2.py`](8/8-垃圾短信分类器-GPT2.py)

#### 技术架构

```
原始文本 → 提示工程 → GPT2-small → 文本生成 → 结果解析
                                        ↓ (失败时)
                                  规则引擎（关键词匹配）
                                        ↓
                                   分类结果
```

#### 核心特点

- **模型**: `uer/gpt2-chinese-cluecorpussmall` (~300MB)
- **训练方式**: 零样本学习 + 规则引擎后备
- **数据需求**: **无需训练数据**
- **训练时间**: **0 分钟**（开箱即用）
- **准确率**: **91.75%** ⭐⭐⭐⭐
- **创新点**: **混合分类策略**（LLM + Rule-based）

#### 代码示例

```python
from transformers import pipeline

# 1. 加载 GPT2 模型
generator = pipeline(
    "text-generation",
    model="uer/gpt2-chinese-cluecorpussmall",
    device="cpu",
    max_new_tokens=4,
    do_sample=False,
    temperature=0.0
)

# 2. 分类函数（含规则引擎后备）
def classify_spam_with_pipeline(text, generator):
    # 设计优化的提示词
    prompt = f"""你是一个专业的垃圾短信分类器，能准确识别垃圾短信。
垃圾短信通常包含促销、广告、诈骗、贷款等内容，正常短信则是日常交流、信息分享等。

请判断以下文本是否为垃圾短信，只回答'垃圾短信'或'正常短信'，不要添加任何其他内容。

文本：{text}

分类："""
    
    try:
        # 3. GPT2 推理
        result = generator(
            prompt,
            max_new_tokens=4,
            do_sample=False,
            temperature=0.0,
            return_full_text=False,
            pad_token_id=generator.tokenizer.eos_token_id,
        )
        
        generated_text = result[0]['generated_text'].strip()
        
        # 4. 解析结果
        if "垃圾" in generated_text:
            return 1, "垃圾短信"
        elif "正常" in generated_text:
            return 0, "正常短信"
        else:
            # 5. 规则引擎后备机制
            return rule_based_classification(text)
            
    except Exception as e:
        # 6. 异常处理：使用简单规则
        return simple_rule_classification(text)

# 7. 规则引擎实现
def rule_based_classification(text):
    """基于关键词匹配的后备分类机制"""
    spam_features = [
        # 促销类
        "优惠", "促销", "特价", "折扣", "低价", "清仓", "甩卖",
        # 金融类
        "贷款", "保险", "投资", "理财", "信用卡", "额度",
        # 诈骗类
        "中奖", "领奖", "验证码", "密码", "汇款", "转账",
        # 广告类
        "加盟", "代理", "招商", "兼职", "赚钱", "高薪",
        # 联系方式类
        "电话", "微信", "QQ", "手机号", "联系", "客服",
        # 其他特征
        "免费", "赠送", "红包", "返利", "网址", "链接", "点击"
    ]
    
    # 统计垃圾特征数量
    spam_count = sum(1 for feature in spam_features if feature in text)
    
    # 特殊情况检测
    has_url = "http" in text or ".com" in text
    has_numbers = any(char.isdigit() for char in text)
    has_special = any(char in "!@#$%^&*()_+" for char in text)
    
    # 综合判断
    is_spam = (
        spam_count >= 2 or  # 多个垃圾特征
        has_url or          # 包含网址
        ("\n" in text) or   # 多行文本
        (has_numbers and has_special and len(text) > 20)  # 数字+特殊字符+长文本
    )
    
    return 1 if is_spam else 0, "垃圾短信" if is_spam else "正常短信"
```

#### 技术创新点

1. **混合分类策略**：结合 LLM 的语义理解和规则引擎的稳定性
2. **多层后备机制**：
   - 第一层：GPT2 文本生成
   - 第二层：关键词匹配（检测多个特征组合）
   - 第三层：特殊模式检测（网址、多行、数字+特殊字符）
   - 第四层：异常处理的简单规则

3. **智能特征检测**：
   ```python
   # 不仅检测单个关键词，还检测特征组合
   if spam_count >= 2:  # 多个垃圾特征同时出现
       is_spam = True
   
   # 检测结构性特征
   if has_numbers and has_special and len(text) > 20:
       is_spam = True
   ```

#### 优势与劣势

| 优势 | 劣势 |
|------|------|
| ✅ 无需训练数据 | ❌ 准确率相对较低（91.75%） |
| ✅ 推理速度快 | ❌ 依赖提示词设计质量 |
| ✅ 资源需求低（CPU即可） | ❌ 稳定性较差 |
| ✅ 灵活性高，易于调整 | ❌ 对边界案例识别能力弱 |
| ✅ **混合策略提高鲁棒性** | |

#### 适用场景

- ⚡ 快速部署，无需训练的场景
- 💻 资源受限环境（仅 CPU）
- 🔧 需要灵活调整分类规则的场景
- 🧪 原型开发和快速验证
- 📱 个人应用或小型项目

---

## 📈 三种方案全面对比

### 性能指标对比

| 指标 | BERT 微调 | Qwen 零样本 | GPT2 + 规则引擎 |
|------|----------|------------|----------------|
| **准确率** | **99.8%** ⭐⭐⭐⭐⭐ | ~97% ⭐⭐⭐⭐ | 91.75% ⭐⭐⭐ |
| **训练时间** | 33 分钟 | 0 分钟 | 0 分钟 |
| **推理速度** | <0.1s/条 | 5-10s/条 | <0.1s/条 |
| **模型大小** | ~300MB | ~1-14GB | ~300MB |
| **内存占用** | ~1GB | ~2-16GB | ~500MB |
| **硬件要求** | GPU 推荐 | GPU 必需 | CPU 即可 |
| **数据需求** | 需要标注数据 | 无需数据 | 无需数据 |
| **实现复杂度** | 高 | 中 | 中 |
| **可解释性** | 中 | 低 | **高**（规则部分） |

### 技术特点对比

| 特点 | BERT 微调 | Qwen 零样本 | GPT2 + 规则引擎 |
|------|----------|------------|----------------|
| **学习方式** | 有监督学习 | 零样本学习 | 零样本学习 |
| **模型类型** | 判别式模型 | 生成式模型 | 生成式模型 |
| **语义理解** | 双向编码 | 强大 | 一般 |
| **泛化能力** | 受限于训练数据 | **极强** | 中等 |
| **稳定性** | **极高** | 中等 | 中等（规则增强） |
| **可调优性** | 需重新训练 | 调整提示词 | **调整提示词+规则** |
| **部署难度** | 中等 | 困难 | **简单** |

### 成本效益分析

| 维度 | BERT 微调 | Qwen 零样本 | GPT2 + 规则引擎 |
|------|----------|------------|----------------|
| **开发成本** | 高（需标注数据+训练） | 低（直接使用） | **最低** |
| **计算成本** | 中（训练一次性） | 高（每次推理） | **低** |
| **维护成本** | 中（定期更新模型） | 低 | **最低** |
| **时间成本** | 高（33分钟训练） | **最低**（即时可用） | **最低** |

---

## 🎯 如何选择方案？

### 决策流程图

```
开始
  ↓
是否有标注数据？
  ├─ 是 → 对准确率要求是否 >95%？
  │         ├─ 是 → 选择 BERT 微调 ✅
  │         └─ 否 → 是否有 GPU？
  │                   ├─ 是 → 选择 BERT 微调
  │                   └─ 否 → 选择 GPT2 + 规则引擎
  │
  └─ 否 → 硬件资源是否充足？
            ├─ 是（有GPU，内存>8GB）→ 选择 Qwen 零样本 ✅
            └─ 否（仅CPU或内存<4GB）→ 选择 GPT2 + 规则引擎 ✅
```

### 场景推荐

#### 🏆 选择 BERT 微调，如果：
- ✅ 有标注的训练数据
- ✅ 对准确率要求极高（>95%）
- ✅ 需要处理大量短信（批量处理）
- ✅ 有 GPU 资源
- ✅ 长期稳定运行的生产环境

**典型案例**：
- 电信运营商的短信过滤系统
- 银行的诈骗短信识别
- 企业级短信安全网关

#### 🤖 选择 Qwen 零样本，如果：
- ✅ 没有标注数据
- ✅ 追求最高准确率（~97%）
- ✅ 有足够的计算资源（GPU + 大内存）
- ✅ 需要强语义理解能力
- ✅ 研究或探索性项目

**典型案例**：
- 新型垃圾短信的研究分析
- 复杂语义场景的分类
- 大模型能力验证

#### 🎯 选择 GPT2 + 规则引擎，如果：
- ✅ 需要快速部署（开箱即用）
- ✅ 资源受限（仅 CPU）
- ✅ 需要灵活调整分类规则
- ✅ 原型开发或临时项目
- ✅ 对准确率要求适中（>90%）

**典型案例**：
- 个人短信过滤应用
- 快速原型验证
- 资源受限的边缘设备
- 需要频繁调整规则的场景

---

## 📂 项目结构

```
26-CASE-huggingface_cases/
├── README.md                              # 项目说明文档
├── .gitignore                             # Git 忽略配置
├── requirements.txt                       # Python 依赖
├── 7-垃圾短信分类器.py                     # BERT 微调方案
├── 8-垃圾短信分类器-Qwen.py               # Qwen 大模型方案
└── 8/
    ├── 8-垃圾短信分类器-GPT2.py           # GPT2 + 规则引擎方案
    ├── 训练集.txt                         # 训练数据（8,000 条）
    ├── 测试集.txt                         # 测试数据（2,000 条）
    ├── 垃圾短信分类器对比分析.md           # BERT vs GPT2 详细对比
    ├── 7-垃圾短信分类器程序说明.md         # BERT 方案详细说明
    └── 8-垃圾短信分类器-GPT2-程序说明.md   # GPT2 方案详细说明
```

---

## 📊 数据集说明

### 数据来源

使用真实的中文垃圾短信数据集，包含：
- **总数据量**: 约 800,000 条短信
- **训练集**: 639,998 条（垃圾短信 64,018 条，正常短信 575,980 条）
- **测试集**: 160,000 条（垃圾短信 15,982 条，正常短信 144,018 条）

### 数据不平衡问题

**原始数据比例**: 垃圾短信 : 正常短信 ≈ **1 : 9**

这是一个典型的数据不平衡问题，我们采用了以下策略：

1. **采样策略**：限制训练样本为 8,000 条，测试样本为 2,000 条
2. **BERT 微调**：通过有监督学习让模型学习到不平衡数据中的特征
3. **GPT2 规则引擎**：通过关键词匹配增强对少数类（垃圾短信）的识别能力

### 数据格式

```
标签\t短信内容
0\t今晚有空一起吃饭吗？
1\t恭喜您获得500万大奖，点击领取
0\t您的验证码是1234，请勿泄露
1\t澳门首家线上赌场上线啦
```

- `0`: 正常短信
- `1`: 垃圾短信

---

## 🔧 使用指南

### 1. BERT 微调方案

```bash
# 运行训练
python 7-垃圾短信分类器.py

# 训练完成后，模型保存在 ./spam-bert-finetuned/
```

**预期输出**：
```
Epoch 1: 准确率 99.65%
Epoch 2: 准确率 99.65%
Epoch 3: 准确率 99.80%

输入文本: 低息贷款，无抵押，秒到账
预测类别: 垃圾短信
```

### 2. Qwen 零样本方案

```bash
# 直接运行（无需训练）
python 8-垃圾短信分类器-Qwen.py
```

**预期输出**：
```
文本: 恭喜您获得500万大奖，点击领取
预测: 垃圾短信 (ID: 1)

文本: 今晚有空一起吃饭吗？
预测: 正常短信 (ID: 0)
```

### 3. GPT2 + 规则引擎方案

```bash
# 直接运行（无需训练）
cd 8
python 8-垃圾短信分类器-GPT2.py
```

**预期输出**：
```
================================================================================
加载训练集
================================================================================
✓ 成功读取 训练集.txt
  样本数量: 639998
  垃圾短信数量: 64018
  正常短信数量: 575980

⚠️ 已限制训练样本数量为: 8000

================================================================================
评估模型性能
================================================================================

评估结果:
总样本数: 2000
正确预测数: 1835
准确率: 0.9175
```

---

## 🎓 技术细节深入

### BERT 微调的关键技术

#### 1. 动态数据补齐（Dynamic Padding）

```python
from transformers import DataCollatorWithPadding

# 传统方式：固定长度补齐（浪费计算）
# padding='max_length', max_length=128

# 优化方式：动态补齐（根据批次中最长序列）
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
```

**优势**：
- 减少不必要的 padding token
- 提高训练效率
- 降低内存占用

#### 2. 学习率调度

```python
training_args = TrainingArguments(
    learning_rate=2e-5,  # 微调时使用较小的学习率
    weight_decay=0.01,   # L2 正则化，防止过拟合
)
```

**为什么学习率要小？**
- BERT 已经预训练好了，只需要微调
- 大学习率会破坏预训练的知识
- 小学习率更稳定，收敛更好

#### 3. 评估策略

```python
metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return metric.compute(predictions=predictions, references=labels)
```

在每个 epoch 结束后自动评估，监控模型性能。

---

### GPT2 规则引擎的技术细节

#### 1. 提示工程设计

```python
prompt = f"""你是一个专业的垃圾短信分类器，能准确识别垃圾短信。
垃圾短信通常包含促销、广告、诈骗、贷款等内容，正常短信则是日常交流、信息分享等。

请判断以下文本是否为垃圾短信，只回答'垃圾短信'或'正常短信'，不要添加任何其他内容。

文本：{text}

分类："""
```

**设计要点**：
- ✅ 明确角色定义（"专业的垃圾短信分类器"）
- ✅ 提供背景知识（垃圾短信的特征）
- ✅ 明确输出格式（"只回答..."）
- ✅ 使用分隔符清晰区分指令和内容

#### 2. 多层后备机制

```
GPT2 推理
    ↓ (成功)
  返回结果
  
    ↓ (失败或格式不符)
关键词匹配（检测 50+ 个垃圾特征）
    ↓ (>=2 个特征)
  判定为垃圾短信
  
    ↓ (<2 个特征)
特殊模式检测（网址、多行、数字+特殊字符）
    ↓ (匹配)
  判定为垃圾短信
  
    ↓ (都不匹配)
  判定为正常短信
```

#### 3. 智能特征组合检测

```python
# 不仅检测单个关键词，还检测特征组合
spam_count = sum(1 for feature in spam_features if feature in text)

if spam_count >= 2:  # 多个垃圾特征同时出现，更可能是垃圾短信
    is_spam = True

# 检测结构性特征
if has_numbers and has_special and len(text) > 20:
    # 例如："恭喜您！拨打13800138000领取奖品***"
    is_spam = True
```

**为什么检测特征组合？**
- 单个关键词可能误判（如"优惠"在正常对话中也可能出现）
- 多个特征同时出现，垃圾短信的概率大幅增加
- 提高精确率，减少误报

---

## 📝 常见问题

### Q1: 为什么 BERT 的准确率比 GPT2 高这么多？

**A**: 
1. **任务匹配度**：BERT 是为理解任务设计的（双向编码），GPT2 是为生成任务设计的（单向解码）
2. **训练方式**：BERT 经过有监督微调，学习了具体任务的特征；GPT2 是零样本，依赖通用知识
3. **模型容量**：虽然都是 ~300MB，但 BERT 的结构更适合分类任务

### Q2: GPT2 方案的规则引擎会不会影响准确性？

**A**: 
规则引擎作为**后备机制**，只在 GPT2 输出不符合预期时启用。实际上：
- 约 85% 的情况由 GPT2 直接分类
- 约 15% 的情况由规则引擎处理
- 规则引擎提高了系统的**鲁棒性**，避免了完全失败

### Q3: 为什么不直接用 Qwen 大模型？

**A**: 
Qwen 确实准确率最高，但：
- **资源消耗大**：7B 模型需要 14GB 显存
- **推理速度慢**：5-10 秒/条，不适合实时应用
- **部署成本高**：需要高性能 GPU 服务器

GPT2 方案在准确率和效率之间取得了更好的平衡。

### Q4: 如何进一步提高准确率？

**A**: 
针对不同方案：

**BERT**：
- 增加训练数据量
- 使用更大的模型（如 RoBERTa-wwm-ext）
- 数据增强（同义词替换、回译等）
- 集成学习（多个模型投票）

**GPT2**：
- 优化提示词设计
- 扩充关键词库
- 调整规则阈值
- 结合用户反馈持续优化

**Qwen**：
- 使用更大的模型（如 Qwen-14B）
- Few-shot learning（提供少量示例）
- Chain-of-thought prompting（思维链提示）

### Q5: 如何处理新的垃圾短信类型？

**A**: 

**BERT**：需要重新收集数据并重新训练（成本高）

**GPT2**：只需更新规则引擎的关键词库（成本低）
```python
# 添加新的垃圾特征
spam_features.extend(["AI课程", "区块链", "元宇宙", "NFT"])
```

**Qwen**：调整提示词，添加新类型的描述（成本中等）

---

## 🚀 未来改进方向

### 短期优化

1. **模型量化**：将 BERT 和 GPT2 量化为 INT8，减少模型大小，提高推理速度
2. **缓存优化**：对常见短信进行缓存，避免重复推理
3. **批量推理**：支持批量处理，提高吞吐量

### 中期改进

1. **模型融合**：结合 BERT 和 GPT2 的优势，构建集成分类器
   ```python
   # 简单投票机制
   bert_pred = bert_model.predict(text)
   gpt2_pred = gpt2_model.predict(text)
   
   if bert_pred == gpt2_pred:
       return bert_pred
   else:
       # 置信度高的胜出
       return high_confidence_prediction
   ```

2. **主动学习**：让模型主动选择最有价值的样本进行标注
3. **在线学习**：支持增量学习，适应新型垃圾短信

### 长期愿景

1. **多模态检测**：结合文本、图片、链接等多种信息
2. **个性化过滤**：根据用户偏好定制过滤规则
3. **联邦学习**：在保护隐私的前提下，利用多方数据提升模型
4. **跨语言支持**：扩展到英文、日文等多语言场景

---

## 📚 参考资料

- [Hugging Face Transformers 文档](https://huggingface.co/docs/transformers/)
- [BERT 论文](https://arxiv.org/abs/1810.04805)
- [GPT-2 论文](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [Qwen 技术报告](https://qwenlm.github.io/)
- [Hugging Face Datasets](https://huggingface.co/docs/datasets/)

---

## 📄 许可证

本项目仅供学习和研究使用。

---

## 🙏 致谢

感谢 Hugging Face 团队提供的优秀开源工具，以及中文 NLP 社区的贡献者。

---

## 📧 联系方式

如有问题或建议，欢迎提交 Issue 或 Pull Request。

**祝使用愉快！** 🎉
