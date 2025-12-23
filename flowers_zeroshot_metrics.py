# ==============================================================================
# 🎯 项目名称: 基于 FG-CLIP 2 的花卉数据集 (Flowers104) 零样本 (Zero-shot) 评估
# 作用:
#   1. 加载预训练的双语细粒度模型 FG-CLIP 2
#   2. 利用集成 Prompt (Prompt Ensembling) 技术构建文本分类器
#   3. 在不经过任何训练的情况下，对 104 类花卉进行迁移学习精度测试
# ==============================================================================

import torch  # 🎯 核心深度学习框架
import os     # 🔍 处理文件路径与环境变量
import sys    # 🔍 系统级参数操作
from torch.utils.data import DataLoader       # ⚡ 高效数据加载批处理器
from torchvision.datasets import ImageFolder  # 📂 自动按文件夹分类的数据集读取器
from tqdm import tqdm                         # 📊 训练/推理进度条显示
# 🤖 HuggingFace 模型加载工具
from transformers import AutoImageProcessor, AutoTokenizer, AutoModelForCausalLM
import numpy as np  # 🔢 数值计算与数组处理

# 引入 sklearn 的指标计算库，用于专业评估模型性能
from sklearn.metrics import (
    accuracy_score,                  # 🎯 准确率
    precision_recall_fscore_support,  # ⚖️ 精确率、召回率、F1
    classification_report            # 📝 详细分类报告
)

# 💡 禁用 Tokenizer 的并行处理以避免在多线程 Dataloader 中可能出现的死锁风险
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ============ [配置区域] ============
# 🎯 模型权重路径: 存放 FG-CLIP 2 模型配置及权重的目录
MODEL_ROOT = "fgclip2-base"

# 📂 数据集路径: 使用验证集 (Validation Set) 进行评估
VAL_DATA_PATH = "./flowers_data/val"

# ⚡ 推理超参数
BATCH_SIZE = 64  # 批次大小：视显存而定，FG-CLIP 2 的输入分辨率通常较高（如 512x512）
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"  # 自动选择运算设备

# ============ [Prompt 模板集成] ============
# 为什么要用多个模板？
# 1. ✅ 消除偏差：单一模板（如 "a photo of"）可能导致模型对某些词汇过拟合
# 2. ✅ 集成效应：对多个模板的特征取平均，能获得更稳健、更准确的语义表示
TEMPLATES = [
    'a photo of a {}.', 'a photo of the hard to see {}.', 'a low resolution photo of the {}.',
    'a rendering of a {}.', 'a cropped photo of the {}.', 'a photo of a hard to see {}.',
    'a photo of a dirty {}.', 'a dark photo of the {}.', 'a drawing of a {}.',
    'a photo of my {}.', 'the plastic {}.', 'a close-up photo of a {}.',
    'a painting of the {}.', 'a painting of a {}.', 'a pixelated photo of the {}.',
    'a cropped photo of a {}.', 'a photo of one {}.', 'a photo of a {}.',
    'a low resolution photo of a {}.', 'a blurry photo of a {}.', 'art of a {}.',
    'a sketch of the {}.', 'a pixelated photo of a {}.', 'a jpeg corrupted photo of the {}.',
    'a photo of the nice {}.', 'art of the {}.', 'a drawing of the {}.', 'a photo of a small {}.',
]


def load_model():
    """
    [cite_start]加载 FG-CLIP 2 模型及关联组件 [cite: 1, 10, 96]

    作用:
    初始化双语细粒度视觉-语言模型，用于特征提取。

    返回:
        model: AutoModelForCausalLM, FG-CLIP 2 模型实例
        [cite_start]tokenizer: AutoTokenizer, 文本分词器 (基于 Gemma 256K 词表) [cite: 98]
        image_processor: AutoImageProcessor, 图像预处理工具
    """
    print(f"Loading FG-CLIP 2 from {MODEL_ROOT}...")

    # 1. 加载文本分词器
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ROOT, trust_remote_code=True)

    # 2. 加载图像处理器 (处理 Resize, Normalize, ToTensor)
    image_processor = AutoImageProcessor.from_pretrained(
        MODEL_ROOT, trust_remote_code=True)

    # 3. 加载核心架构模型
    # local_files_only=True: 强制从本地路径加载
    # .eval(): 设置为评估模式，关闭 Dropout 和 BatchNorm 的动态更新
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ROOT, trust_remote_code=True, local_files_only=True
    ).to(DEVICE).eval()

    return model, tokenizer, image_processor


def compute_text_embeddings_ensembled(model, tokenizer, class_names):
    """
    计算集成后的文本特征分类器权重

    作用:
    将 104 个类别的标签转换为具备丰富语义的文本特征向量（即零样本分类器）。

    参数:
        model: 预训练模型
        tokenizer: 文本分词器
        class_names: list[str], 类别名称列表，例如 ['sunflower', 'daisy', ...]

    返回:
        all_features: torch.Tensor
                     最终的分类器权重，shape: [N_classes, feature_dim] (例如: [104, 768])
    """
    print(
        f"Computing ensembled text features for {len(class_names)} classes...")

    # 1. 预处理类别名称：将文件夹名中的下划线替换为空格，更符合自然语言习惯
    cleaned_names = [c.replace('_', ' ') for c in class_names]

    # 2. 构造所有可能的 Prompt 组合
    # 策略: 104 类 * 28 个模板 = 2912 条文本
    all_prompts = []
    for name in cleaned_names:
        for t in TEMPLATES:
            all_prompts.append(t.format(name))

    text_features_list = []

    # 3. 批量推理计算文本特征
    batch_size = 256  # ⚡ 文本编码器较轻，可以并行处理更大批次
    with torch.no_grad():
        for i in range(0, len(all_prompts), batch_size):
            batch = all_prompts[i:i+batch_size]
            # inputs shape: [256, 64] (64 为最大序列长度)
            inputs = tokenizer(batch, padding="max_length", max_length=64,
                               truncation=True, return_tensors="pt").to(DEVICE)
            try:
                # 提取文本特征 [B, 768]
                feats = model.get_text_features(**inputs)
            except TypeError:
                # 兼容性处理: 部分版本需要显式说明 walk_type
                feats = model.get_text_features(**inputs, walk_type="short")
            text_features_list.append(feats.cpu())  # 先移回 CPU 节省显存

    # 4. 特征聚合 (Prompt Ensembling)
    # ============ 维度变换说明 ============
    # 1. cat 结果: [N_classes * N_templates, 768] -> [2912, 768]
    all_features = torch.cat(text_features_list, dim=0)

    # 2. Reshape: [104, 28, 768]
    # 3. Mean(dim=1): 对 28 个模板取平均 -> [104, 768]
    all_features = all_features.view(
        len(class_names), len(TEMPLATES), -1).mean(dim=1)

    # 4. L2 归一化: 使得每个向量模长为 1，方便后续计算余弦相似度
    # 数学公式: normalized = x / ||x||_2
    all_features = all_features / all_features.norm(p=2, dim=-1, keepdim=True)

    return all_features.to(DEVICE)


def collate_fn(batch):
    """
    批处理校对函数

    作用:
    将 ImageFolder 读取到的 [(PIL_Img, Label), ...] 结构解耦成独立的列表和张量。
    """
    images = [item[0] for item in batch]  # PIL 图片列表
    labels = torch.tensor([item[1] for item in batch])  # 类别标签张量 [B]
    return images, labels


def main():
    # 🚀 1. 环境准备与数据检查
    if not os.path.exists(VAL_DATA_PATH):
        print(f"Error: 找不到验证集目录 {VAL_DATA_PATH}。")
        return

    # 🤖 2. 模型加载
    model, tokenizer, processor = load_model()

    # 📂 3. 数据集加载
    print("Loading Validation Dataset...")
    val_dataset = ImageFolder(root=VAL_DATA_PATH, transform=None)

    # 🔍 4. 构建零样本分类器 (Textual Classifier)
    # 计算过程: 每个类别的所有模板平均特征 -> [104, 768]
    text_features = compute_text_embeddings_ensembled(
        model, tokenizer, val_dataset.classes)

    # ⚡ 5. 准备 Dataloader
    dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=4, collate_fn=collate_fn)

    # 收集变量
    all_preds = []
    all_labels = []

    # ============ 数据流示意图 ============
    #
    #   图像 [B, 3, 512, 512]         文本特征 [104, 768]
    #           ↓ (Vision Encoder)            ↑
    #   图像特征 [B, 768] ——————————————→ 矩阵相乘 (@)
    #                                     ↓
    #                           相似度分数 [B, 104]
    #                                     ↓ (Argmax)
    #                                预测类别 [B]
    #
    # =====================================

    print("Start Zero-shot evaluation on Flowers Validation Set...")
    with torch.no_grad():
        for images, labels in tqdm(dataloader):
            # labels: [B]
            labels = labels.to(DEVICE)

            # 1. 预处理图像并提取特征
            # inputs 包含 pixel_values: [B, 3, H, W]
            inputs = processor(images=images, return_tensors="pt").to(DEVICE)

            # [cite_start]img_feats shape: [B, 768] [cite: 113]
            img_feats = model.get_image_features(**inputs)

            # 2. 图像特征 L2 归一化
            # 为什么归一化？保证点积结果等价于余弦相似度 [-1, 1]
            img_feats = img_feats / img_feats.norm(p=2, dim=-1, keepdim=True)

            # 3. 计算相似度 (Cosine Similarity)
            # 数学公式: logits = X · Y^T
            # [B, 768] @ [768, 104] -> [B, 104]
            logits = img_feats @ text_features.T

            # 4. 获取预测结果
            # 取分值最高的一项作为预测类别
            preds = logits.argmax(dim=1)  # [B]

            # 5. 存储统计
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # ============ 指标计算与总结 ============
    print("\ncomputing metrics...")

    # 🎯 准确率计算
    accuracy = accuracy_score(all_labels, all_preds)

    # ⚖️ 精确率/召回率/F1
    # average='weighted': 对 104 类指标按样本权重求和，由于花卉样本分布可能不均，此项更公平
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='weighted', zero_division=0
    )

    print("\n" + "="*40)
    print(" 🏆 Zero-shot Evaluation Results ")
    print("="*40)
    print(f"🎯 Accuracy          : {accuracy*100:.2f}%")
    print(f"⚖️ Weighted Precision: {precision*100:.2f}%")
    print(f"⚖️ Weighted Recall    : {recall*100:.2f}%")
    print(f"⚖️ Weighted F1-Score  : {f1*100:.2f}%")
    print("="*40 + "\n")

    # ============ 设计亮点总结 ============
    # 1. [集成文本]: 28个模板平均显著降低了单模板的语义随机性。
    # [cite_start]2. [细粒度对齐]: FG-CLIP 2 的区域增强能力在花卉这种高相似度任务上极具优势 [cite: 10, 26]。
    # 3. [显存效率]: 仅计算文本权重一次并缓存，图像端采用批量归一化矩阵乘法，推理速度极快。


if __name__ == "__main__":
    main()
