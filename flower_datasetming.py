import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from torchvision.datasets import ImageFolder

# ================= 配置区域 =================
# 请确保这里指向你的训练集路径，因为训练集的分布对模型影响最大
DATA_ROOT = "./flowers_data/train"
# 如果你想看整体分布，也可以指向包含 train/val/test 的上级目录，稍作修改即可
# ===========================================


def plot_class_distribution(data_dir, save_path="class_distribution.png"):
    """
    统计并绘制花卉数据集的类别分布长尾图
    """
    if not os.path.exists(data_dir):
        print(f"❌ 错误: 找不到目录 {data_dir}")
        return

    print(f"正在扫描目录: {data_dir} ...")

    # 1. 使用 ImageFolder 快速统计
    # ImageFolder 会自动扫描子文件夹作为类别
    dataset = ImageFolder(root=data_dir)

    # 获取类别名称列表
    classes = dataset.classes
    # 获取所有样本的标签索引
    targets = dataset.targets

    # 2. 统计每个类别的数量
    class_counts = {}
    for label_idx in targets:
        class_name = classes[label_idx]
        class_counts[class_name] = class_counts.get(class_name, 0) + 1

    # 转换为 DataFrame 方便绘图
    df = pd.DataFrame(list(class_counts.items()), columns=['Class', 'Count'])

    # 3. 按数量从大到小排序 (这是展示"长尾"的关键)
    df = df.sort_values(by='Count', ascending=False).reset_index(drop=True)

    # 计算统计数据
    total_imgs = df['Count'].sum()
    max_count = df['Count'].max()
    min_count = df['Count'].min()
    mean_count = df['Count'].mean()

    print(f"✅ 统计完成:")
    print(f" - 总图片数: {total_imgs}")
    print(f" - 类别总数: {len(df)}")
    print(f" - 最多样本类: {df.iloc[0]['Class']} ({max_count} 张)")
    print(f" - 最少样本类: {df.iloc[-1]['Class']} ({min_count} 张)")
    print(f" - 平均样本数: {mean_count:.1f} 张")

    # 4. 绘图设置
    plt.figure(figsize=(15, 8))
    sns.set_theme(style="whitegrid")

    # 绘制条形图
    # x轴使用排序后的索引，而不是类名(104个名字太挤了)，只标注关键点
    ax = sns.barplot(x=df.index, y='Count', data=df,
                     palette="viridis", edgecolor=None)

    # 5. 添加装饰
    plt.title(f'Class Distribution of Flowers104 Dataset (Sorted)\nTotal Images: {total_imgs}, Classes: {len(df)}',
              fontsize=16, pad=20)
    plt.xlabel('Flower Classes (Sorted by Size)', fontsize=14)
    plt.ylabel('Number of Images', fontsize=14)

    # 在图中标注统计线
    plt.axhline(y=mean_count, color='r', linestyle='--',
                linewidth=2, label=f'Mean Count: {mean_count:.1f}')
    plt.legend(fontsize=12)

    # 优化 X 轴刻度：每隔 10 个显示一个刻度，避免拥挤
    plt.xticks(ticks=range(0, 104, 5), labels=range(
        1, 105, 5), rotation=0, fontsize=10)

    # 6. 保存与显示
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"📊 图表已保存至: {save_path}")
    # plt.show() # 如果在 Jupyter 中运行，取消注释此行


if __name__ == "__main__":
    plot_class_distribution(DATA_ROOT)
