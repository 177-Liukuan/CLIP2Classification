# ==============================================================================
# 🎯 项目名称: 基于 FG-CLIP 2 的花卉数据集 (Flowers104) 零样本 (Zero-shot) 评估
# 作用:
#   1. 加载预训练的双语细粒度模型 FG-CLIP 2
#   2. 直接使用类别标签构建文本分类器（不使用模板集成）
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

# ============ [核心修改：移除模板集成，直接使用类别标签] ============
# 不再使用多个Prompt模板，仅用原始类别名称作为文本描述
# 保持类别名称清洗逻辑（下划线替换为空格），提升语义匹配准确性


def load_model():
    """
    加载 FG-CLIP 2 模型及关联组件

    作用:
    初始化双语细粒度视觉-语言模型，用于特征提取。

    返回:
        model: AutoModelForCausalLM, FG-CLIP 2 模型实例
        tokenizer: AutoTokenizer, 文本分词器 (基于 Gemma 256K 词表)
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


def compute_text_embeddings_direct(model, tokenizer, class_names):
    """
    直接使用类别标签计算文本特征（核心修改：移除模板集成）

    作用:
    将 104 个类别的原始标签转换为文本特征向量（零样本分类器），无模板扩展。

    参数:
        model: 预训练模型
        tokenizer: 文本分词器
        class_names: list[str], 类别名称列表，例如 ['sunflower', 'daisy', ...]

    返回:
        text_features: torch.Tensor
                     最终的分类器权重，shape: [N_classes, feature_dim] (例如: [104, 768])
    """
    print(
        f"Computing direct text features for {len(class_names)} classes (no prompt ensembling)...")

    # 1. 预处理类别名称：将文件夹名中的下划线替换为空格，符合自然语言习惯
    cleaned_names = [c.replace('_', ' ') for c in class_names]
    # 可选优化：为每个类别添加简单前缀（如"{}"→"a {}"），提升语义完整性（不影响核心需求）
    # cleaned_names = [f"{c}" for c in cleaned_names]  # 纯原始标签，无任何前缀

    print("  Cleaned class names :", cleaned_names)

    # 2. 直接对清洗后的类别名称进行分词编码
    with torch.no_grad():
        # inputs shape: [104, 64] (64 为最大序列长度)
        inputs = tokenizer(cleaned_names, padding="max_length", max_length=64,
                           truncation=True, return_tensors="pt").to(DEVICE)
        try:
            # 提取文本特征 [N_classes, 768]
            text_features = model.get_text_features(**inputs)
        except TypeError:
            # 兼容性处理: 部分版本需要显式说明 walk_type
            text_features = model.get_text_features(
                **inputs, walk_type="short")

    # 3. L2 归一化: 使得每个向量模长为 1，保证点积等价于余弦相似度
    text_features = text_features / \
        text_features.norm(p=2, dim=-1, keepdim=True)

    return text_features.to(DEVICE)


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
    # 核心修改：调用无模板集成的文本特征计算函数，直接用类别标签
    text_features = compute_text_embeddings_direct(
        model, tokenizer, val_dataset.classes)

    # ⚡ 5. 准备 Dataloader
    dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=4, collate_fn=collate_fn)

    # 收集变量
    all_preds = []
    all_labels = []

    # ============ 核心流程保持不变：图像特征 ↔ 文本特征点积求相似度 ============
    #
    #   图像 [B, 3, 512, 512]         文本特征 [104, 768]
    #           ↓ (Vision Encoder)            ↑
    #   图像特征 [B, 768] ——————————————→ 矩阵相乘 (@) （点积）
    #                                     ↓
    #                           相似度分数 [B, 104]
    #                                     ↓ (Argmax)
    #                                预测类别 [B]
    #
    # =====================================

    print("Start Zero-shot evaluation (direct label matching, no prompt ensembling)...")
    with torch.no_grad():
        for images, labels in tqdm(dataloader):
            # labels: [B]
            labels = labels.to(DEVICE)

            # 1. 预处理图像并提取特征
            # inputs 包含 pixel_values: [B, 3, H, W]
            inputs = processor(images=images, return_tensors="pt").to(DEVICE)

            # img_feats shape: [B, 768]
            img_feats = model.get_image_features(**inputs)

            # 2. 图像特征 L2 归一化
            # 保证点积结果等价于余弦相似度 [-1, 1]
            img_feats = img_feats / img_feats.norm(p=2, dim=-1, keepdim=True)

            # 3. 计算相似度（直接点积：图像特征 × 文本特征转置）
            # 数学公式: logits = X · Y^T （点积等价于余弦相似度，因已归一化）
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

    print("\n" + "="*45)
    print(" 🏆 Zero-shot Evaluation Results (Direct Label Matching) ")
    print("="*45)
    print(f"🎯 Accuracy          : {accuracy*100:.2f}%")
    print(f"⚖️ Weighted Precision: {precision*100:.2f}%")
    print(f"⚖️ Weighted Recall    : {recall*100:.2f}%")
    print(f"⚖️ Weighted F1-Score  : {f1*100:.2f}%")
    print("="*45 + "\n")

    # ============ 修改说明 ============
    # 1. 移除所有Prompt模板，直接使用原始类别标签构建文本分类器；
    # 2. 保留类别名称清洗（下划线转空格），避免文件夹命名格式影响语义；
    # 3. 相似度计算逻辑不变：归一化后的图像特征与文本特征直接点积；
    # 4. 相比模板集成，该方案更简洁，但可能因语义描述单一导致精度略降。


if __name__ == "__main__":
    main()
