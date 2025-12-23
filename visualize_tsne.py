import torch
import torch.nn as nn
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize  # 新增：用于特征归一化
from torch.utils.data import TensorDataset, DataLoader
import matplotlib

# 设置后端，防止无显示器报错
matplotlib.use('Agg')

# ================= 1. 模型定义 (必须与大作业架构一致) =================


class DynamicMLPProbe(nn.Module):
    """
    Advanced MLP 架构 [cite: 138]
    结构：768 -> 1024 (Expansion) -> 512 (Bottleneck) -> 104 (Classifier) [cite: 141]
    """

    def __init__(self, input_dim, num_classes, hidden_dims=[1024, 512], dropout_rate=0.1):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.GELU(),  # 使用 GELU 激活函数 [cite: 148]
                nn.Dropout(p=dropout_rate)
            ])
            in_dim = h_dim

        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(in_dim, num_classes)

    def forward(self, x):
        feat = self.features(x)
        return self.classifier(feat)

# ================= 2. 核心可视化函数 (量化增强版) =================


def compute_enhanced_tsne(features, labels, title, save_path, selected_classes):
    """
    增强版可视化：执行 L2 归一化后计算轮廓系数
    """
    print(f"[{title}] 正在处理...")

    # 1. 类别筛选
    mask = np.isin(labels, selected_classes)
    viz_features = features[mask]
    viz_labels = labels[mask]

    # 2. 【核心优化】执行 L2 归一化
    # 这确保了所有层级的特征都在相同的尺度下进行几何距离评估
    viz_features_norm = normalize(viz_features, axis=1)

    # 3. 计算量化指标：轮廓系数
    # 此时得分将真实反映类别在超球面上的分离程度
    s_score = silhouette_score(viz_features_norm, viz_labels)
    print(f"  -> 归一化后的轮廓系数: {s_score:.4f}")

    # 4. 计算 t-SNE
    print(f"  -> 执行 t-SNE 降维...")
    tsne = TSNE(n_components=2, init='pca',
                learning_rate='auto', random_state=42, n_jobs=-1)
    features_2d = tsne.fit_transform(viz_features_norm)

    # 5. 绘图
    plt.figure(figsize=(12, 10))
    sns.scatterplot(
        x=features_2d[:, 0], y=features_2d[:, 1],
        hue=viz_labels,
        palette="husl",
        legend='full',
        s=60, alpha=0.8, edgecolors='w', linewidth=0.5
    )

    plt.title(f"{title}\nNormalized Silhouette Score: {s_score:.4f}",
              fontsize=16, fontweight='bold')
    plt.axis('off')
    plt.legend(bbox_to_anchor=(1.05, 1),
               loc='upper left', title="Flowers Classes")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  -> 图像已成功保存至: {save_path}")
    return s_score

# ================= 3. 数据加载与模型映射 =================


def load_data(args):
    print(f"加载测试集特征缓存: {args.cache_dir}...")
    test_X = torch.load(os.path.join(args.cache_dir, "test_features.pt"))
    test_y = torch.load(os.path.join(args.cache_dir, "test_labels.pt"))
    return test_X, test_y


def load_checkpoint(model, ckpt_path, device):
    print(f"加载预训练权重: {ckpt_path}...")
    ckpt = torch.load(ckpt_path, map_location=device)

    # 兼容多种保存格式
    state_dict = ckpt.get('state_dict', ckpt.get(
        'model_state_dict', ckpt.get('model', ckpt)))

    new_state_dict = {}
    for k, v in state_dict.items():
        name = k.replace("module.", "")
        if name.startswith("net."):
            idx = int(name.split('.')[1])
            new_name = name.replace("net.", "features.") if idx < 8 else name.replace(
                f"net.{idx}.", "classifier.")
            new_state_dict[new_name] = v
        else:
            new_state_dict[name] = v
    model.load_state_dict(new_state_dict, strict=False)
    return model

# ================= 4. 主程序 =================


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default="./features_cache")
    parser.add_argument("--ckpt_path", type=str,
                        required=True, help="训练好的 best_model.pth 路径")
    parser.add_argument("--num_viz", type=int, default=12, help="抽样可视化的花卉类别数")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_dir = os.path.dirname(args.ckpt_path)
    random.seed(42)

    # 1. 准备数据
    test_X, test_y = load_data(args)
    labels_np = test_y.numpy()

    # 抽样 12 类花卉以保证可视化清晰度
    unique_classes = np.unique(labels_np)
    selected_classes = random.sample(list(unique_classes), args.num_viz)
    print(f"抽样类别 ID: {selected_classes}")

    # 2. 准备模型并提取中间层
    model = DynamicMLPProbe(
        input_dim=768, num_classes=104, hidden_dims=[1024, 512])
    model = load_checkpoint(model, args.ckpt_path, device)
    model.to(device).eval()

    # 第一块输出 (L1 Expansion)
    feat_l1_extractor = nn.Sequential(*list(model.features.children())[:4])

    l1_list, l2_list, out_list = [], [], []
    loader = DataLoader(TensorDataset(test_X), batch_size=1024)

    with torch.no_grad():
        for (bx,) in loader:
            bx = bx.to(device)
            l1_list.append(feat_l1_extractor(bx).cpu().numpy())
            l2_list.append(model.features(bx).cpu().numpy())
            out_list.append(model(bx).cpu().numpy())

    # 3. 执行分层对比可视化
    final_scores = {}

    # 阶段 0: 原始 FG-CLIP 2 [cite: 73]
    final_scores['Raw_768'] = compute_enhanced_tsne(
        test_X.numpy(), labels_np, "Stage 0: Raw FG-CLIP 2 (768-dim)",
        os.path.join(save_dir, "viz_0_raw.png"), selected_classes
    )

    # 阶段 1: Expansion 层 (1024-dim)
    final_scores['MLP_L1'] = compute_enhanced_tsne(
        np.concatenate(
            l1_list), labels_np, "Stage 1: MLP L1 Expansion (1024-dim)",
        os.path.join(save_dir, "viz_1_L1.png"), selected_classes
    )

    # 阶段 2: Bottleneck 层 (512-dim)
    final_scores['MLP_L2'] = compute_enhanced_tsne(
        np.concatenate(
            l2_list), labels_np, "Stage 2: MLP L2 Bottleneck (512-dim)",
        os.path.join(save_dir, "viz_2_L2.png"), selected_classes
    )

    # 阶段 3: Output 层 (104-dim) [cite: 144]
    final_scores['Output'] = compute_enhanced_tsne(
        np.concatenate(
            out_list), labels_np, "Stage 3: MLP Output Logits (104-dim)",
        os.path.join(save_dir, "viz_3_Output.png"), selected_classes
    )

    # 4. 打印量化报告
    print("\n" + "="*50)
    print(" 📊 特征空间解耦质量量化报告 (Normalized Metrics)")
    print("-" * 50)
    for stage, score in final_scores.items():
        print(f" {stage:<15} Silhouette Score: {score:.4f}")
    print("="*50)


if __name__ == "__main__":
    main()
