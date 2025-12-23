# ==============================================================================
# 导入所需的库
# ==============================================================================
import torch  # PyTorch 深度学习框架
import torch.nn as nn  # 神经网络模块
import torch.optim as optim  # 优化器
import os  # 操作系统接口
import sys  # 系统相关参数 and 函数
import json  # JSON 编码和解码
import datetime  # 日期和时间处理
import random  # 生成伪随机数
import pandas as pd  # 数据分析库
import numpy as np  # 数值计算库
import matplotlib.pyplot as plt  # 绘图库
import seaborn as sns  # 基于 Matplotlib 的高级绘图库
from torch.utils.data import DataLoader, TensorDataset, Dataset  # 数据加载工具
from torchvision.datasets import ImageFolder  # 图像文件夹数据集加载器

# === 导入 sklearn 评估指标 ===
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize

from tqdm import tqdm  # 进度条工具
from PIL import Image  # 图像处理库
from transformers import AutoImageProcessor, AutoModelForCausalLM  # Hugging Face 模型工具

# ================= 配置区域 =================
# 1. 路径配置
MODEL_ROOT = "fgclip2-base"
DATA_ROOT = "./flowers_data"
CACHE_DIR = "./features_cache_flowers"

TIMESTAMP = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
RUN_NAME = f"Flowers104_MLP_Advanced_{TIMESTAMP}"  # 更改了运行名称前缀
RESULT_DIR = os.path.join("result_flowers", RUN_NAME)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

# 2. 训练超参数
BATCH_SIZE_EXTRACT = 64
BATCH_SIZE_TRAIN = 256
LR = 1e-2
EPOCHS = 150
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
NUM_CLASSES = 104
SEED = 12  # 随机种子
LABEL_SMOOTHING = 0.1  # 标签平滑强度
# ===========================================

# === 固定随机种子函数 ===


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[Info] Random seed set to {seed}")

# === 日志工具类 ===


class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()


sys.stdout = Logger(os.path.join(RESULT_DIR, "training_log.txt"))

# === 数据集与特征提取 ===


class FlowerTestDataset(Dataset):
    def __init__(self, root_dir):
        self.root_dir = root_dir
        self.image_files = [f for f in os.listdir(
            root_dir) if f.lower().endswith(('.jpg', '.jpeg'))]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        filename = self.image_files[idx]
        img_path = os.path.join(self.root_dir, filename)
        image = Image.open(img_path).convert('RGB')
        image_id = os.path.splitext(filename)[0]
        return image, image_id


def load_backbone():
    print(f"Loading FG-CLIP 2 from {MODEL_ROOT}...")
    processor = AutoImageProcessor.from_pretrained(
        MODEL_ROOT, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ROOT, trust_remote_code=True, local_files_only=True
    ).to(DEVICE).eval()
    return model, processor


def extract_features(dataset, is_test=False):
    backbone, processor = load_backbone()

    def collate_fn(batch):
        images = [item[0] for item in batch]
        targets = [item[1] for item in batch]
        if not is_test:
            targets = torch.tensor(targets)
        return images, targets

    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE_EXTRACT,
                            shuffle=False, num_workers=4, collate_fn=collate_fn)
    all_features, all_targets = [], []

    print(
        f"Extracting features ({'Test Set' if is_test else 'Train/Val Set'})...")
    with torch.no_grad():
        for images, targets in tqdm(dataloader):
            inputs = processor(images=images, return_tensors="pt").to(DEVICE)
            features = backbone.get_image_features(**inputs)
            features = features / features.norm(p=2, dim=-1, keepdim=True)
            all_features.append(features.cpu())
            if is_test:
                all_targets.extend(targets)
            else:
                all_targets.append(targets)

    all_features = torch.cat(all_features)
    if not is_test:
        all_targets = torch.cat(all_targets)
    del backbone, processor
    torch.cuda.empty_cache()
    return all_features, all_targets


def get_data_smart():
    files = {
        'train': ("train_features.pt", "train_labels.pt", 'train'),
        'val': ("val_features.pt", "val_labels.pt", 'val'),
        'test': ("test_features.pt", "test_ids.json", 'test')
    }
    data = {}

    for key, (feat_file, label_file, folder) in files.items():
        feat_path = os.path.join(CACHE_DIR, feat_file)
        lbl_path = os.path.join(CACHE_DIR, label_file)

        if os.path.exists(feat_path):
            print(f"Found cached {key.upper()} features.")
            data[f'{key}_X'] = torch.load(feat_path)
            if key == 'test':
                with open(lbl_path, 'r') as f:
                    data[f'{key}_ids'] = json.load(f)
            else:
                data[f'{key}_y'] = torch.load(lbl_path)
        else:
            print(f"Extracting {key.upper()} features...")
            if key == 'test':
                ds = FlowerTestDataset(os.path.join(DATA_ROOT, 'test'))
                feats, ids = extract_features(ds, is_test=True)
                torch.save(feats, feat_path)
                with open(lbl_path, 'w') as f:
                    json.dump(ids, f)
                data[f'{key}_X'], data[f'{key}_ids'] = feats, ids
            else:
                ds = ImageFolder(os.path.join(DATA_ROOT, folder))
                feats, lbls = extract_features(ds, is_test=False)
                torch.save(feats, feat_path)
                torch.save(lbls, lbl_path)
                data[f'{key}_X'], data[f'{key}_y'] = feats, lbls

    return data['train_X'], data['train_y'], data['val_X'], data['val_y'], data['test_X'], data['test_ids']

# === 模型定义：采用了你选择的 AdvancedMLP 结构 ===


class LinearProbe(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),  # 使用 GELU 替代 ReLU
            nn.Dropout(0.1),  # 高 Dropout 防止过拟合

            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),  # 使用 GELU 替代 ReLU
            nn.Dropout(0.1),  # 高 Dropout 防止过拟合

            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.net(x)

# === Top-K 准确率计算函数 ===


def calc_accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.item() * 100.0 / batch_size)
        return res

# === 绘图工具 ===


def save_plots(history, save_dir):
    plt.figure(figsize=(14, 6))

    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss', color='tab:red')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Top-1 Acc',
             color='tab:orange', linestyle='--')
    plt.plot(history['val_acc'], label='Val Top-1 Acc', color='tab:blue')
    plt.title('Accuracy: Train vs Validation')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"), dpi=300)
    plt.close()

# === ROC 曲线绘制 ===


def save_roc_curve(y_true, y_probs, num_classes, save_dir):
    y_true_bin = label_binarize(y_true, classes=range(num_classes))
    fpr, tpr, _ = roc_curve(y_true_bin.ravel(), y_probs.ravel())
    roc_auc = auc(fpr, tpr)

    auc_list = []
    for i in range(num_classes):
        try:
            auc_list.append(
                auc(*roc_curve(y_true_bin[:, i], y_probs[:, i])[:2]))
        except:
            pass
    macro_auc = np.mean(auc_list) if auc_list else 0

    plt.figure(figsize=(8, 8))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'Micro-average ROC (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve (Macro AUC = {macro_auc:.4f})')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(save_dir, "roc_curve.png"), dpi=300)
    plt.close()

    return roc_auc, macro_auc


def save_confusion_matrix(y_true, y_pred, save_dir):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(20, 18))
    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues',
                xticklabels=False, yticklabels=False)
    plt.title(f'Confusion Matrix ({NUM_CLASSES} Classes)')
    plt.savefig(os.path.join(save_dir, "confusion_matrix.png"), dpi=300)
    plt.close()

# === 主程序 ===


def main():
    setup_seed(SEED)

    # [新增] 构建超参数字典以便打印和保存
    hyperparams = {
        "Run Name": RUN_NAME,
        "Timestamp": TIMESTAMP,
        "Model Backbone": MODEL_ROOT,
        "Learning Rate": LR,
        "Epochs": EPOCHS,
        "Batch Size (Train)": BATCH_SIZE_TRAIN,
        "Batch Size (Extract)": BATCH_SIZE_EXTRACT,
        "Device": str(DEVICE),
        "Number of Classes": NUM_CLASSES,
        "Random Seed": SEED,
        "Label Smoothing": LABEL_SMOOTHING,
        "Optimizer": "AdamW",
        "Weight Decay": 1e-4,
        "Scheduler": "CosineAnnealingLR",
        "Architecture": "AdvancedMLP (Linear -> BN -> GELU -> Dropout(0.5) -> Linear -> BN -> GELU -> Dropout(0.5) -> Linear)"
    }

    # [新增] 打印超参数表格
    print("\n" + "="*55)
    print("🚀 EXPERIMENT HYPERPARAMETERS")
    print("="*55)
    for k, v in hyperparams.items():
        print(f"{k:<25}: {v}")
    print("="*55 + "\n")

    print(f"=== Experiment Started: {RUN_NAME} ===")

    # 获取数据
    train_X, train_y, val_X, val_y, test_X, test_ids = get_data_smart()
    print(
        f"Data Loaded. Train: {train_X.shape}, Val: {val_X.shape}, Test: {test_X.shape}")

    train_loader = DataLoader(TensorDataset(
        train_X, train_y), batch_size=BATCH_SIZE_TRAIN, shuffle=True)
    val_loader = DataLoader(TensorDataset(val_X, val_y),
                            batch_size=BATCH_SIZE_TRAIN, shuffle=False)

    # 初始化模型
    model = LinearProbe(input_dim=768, num_classes=NUM_CLASSES).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # 损失函数使用 Label Smoothing
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    history = {'train_loss': [], 'train_acc': [], 'val_acc': []}
    best_acc = 0.0
    best_model_state = None

    print("\n--- Training Advanced MLP ---")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        train_correct = 0
        train_total = 0

        for bx, by in train_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad()

            # [可选优化] 可以在这里加入微量特征噪声
            # bx = bx + torch.randn_like(bx) * 0.005

            outputs = model(bx)
            loss = criterion(outputs, by)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            acc1, _ = calc_accuracy(outputs, by, topk=(1, 5))
            train_correct += (acc1 * by.size(0) / 100)
            train_total += by.size(0)

        scheduler.step()
        avg_loss = total_loss / len(train_loader)
        train_acc = 100 * train_correct / train_total

        history['train_loss'].append(avg_loss)
        history['train_acc'].append(train_acc)

        # 验证
        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                outputs = model(bx)
                acc1, _ = calc_accuracy(outputs, by, topk=(1, 5))
                val_correct += (acc1 * by.size(0) / 100)
                val_total += by.size(0)

        val_acc = 100 * val_correct / val_total
        history['val_acc'].append(val_acc)

        if val_acc > best_acc:
            best_acc = val_acc
            best_model_state = model.state_dict()
            torch.save(best_model_state, os.path.join(
                RESULT_DIR, "best_model.pth"))

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(
                f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc:.2f}% (Best: {best_acc:.2f}%)")

    # 详细评估
    print("\n--- Computing Detailed Metrics ---")
    model.load_state_dict(best_model_state)
    model.eval()

    all_preds, all_labels, all_probs = [], [], []
    top1_count, top5_count, total_count = 0, 0, 0

    with torch.no_grad():
        for bx, by in val_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            outputs = model(bx)

            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(by.cpu().numpy())

            probs = torch.softmax(outputs, dim=1)
            all_probs.extend(probs.cpu().numpy())

            acc1, acc5 = calc_accuracy(outputs, by, topk=(1, 5))
            top1_count += (acc1 * by.size(0) / 100)
            top5_count += (acc5 * by.size(0) / 100)
            total_count += by.size(0)

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    final_top1 = 100 * top1_count / total_count
    final_top5 = 100 * top5_count / total_count
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average='weighted', zero_division=0)

    micro_auc, macro_auc = save_roc_curve(
        all_labels, all_probs, NUM_CLASSES, RESULT_DIR)

    print("-" * 40)
    print(f"Final Top-1 Accuracy : {final_top1:.2f}%")
    print(f"Final Top-5 Accuracy : {final_top5:.2f}%")
    print(f"Weighted Precision   : {precision*100:.2f}%")
    print(f"Weighted Recall      : {recall*100:.2f}%")
    print(f"Weighted F1-Score    : {f1*100:.2f}%")
    print(f"Micro-Average AUC    : {micro_auc:.4f}")
    print(f"Macro-Average AUC    : {macro_auc:.4f}")
    print("-" * 40)

    # [新增] 将超参数也存入 JSON 文件中
    metrics_data = {
        "hyperparameters": hyperparams,  # 记录配置信息
        "best_val_accuracy": best_acc,
        "final_top1": final_top1,
        "final_top5": final_top5,
        "weighted_precision": precision,
        "weighted_recall": recall,
        "weighted_f1": f1,
        "micro_auc": micro_auc,
        "macro_auc": macro_auc,
        "training_history": history
    }
    with open(os.path.join(RESULT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics_data, f, indent=4)

    cls_report = classification_report(all_labels, all_preds, zero_division=0)
    with open(os.path.join(RESULT_DIR, "classification_report.txt"), "w") as f:
        f.write(cls_report)

    save_plots(history, RESULT_DIR)
    save_confusion_matrix(all_labels, all_preds, RESULT_DIR)

    # 生成提交文件
    print("\n--- Generating Submission ---")
    test_loader = DataLoader(
        test_X, batch_size=BATCH_SIZE_TRAIN, shuffle=False)
    test_preds = []
    with torch.no_grad():
        for bx in test_loader:
            bx = bx.to(DEVICE)
            preds = model(bx).argmax(dim=1).cpu().numpy()
            test_preds.extend(preds)

    submission = pd.DataFrame({'id': test_ids, 'label': test_preds})
    submission.to_csv(os.path.join(RESULT_DIR, "submission.csv"), index=False)
    submission.to_csv("submission.csv", index=False)

    print(f"✅ Experiment Completed! Results in {RESULT_DIR}")


if __name__ == "__main__":
    main()
