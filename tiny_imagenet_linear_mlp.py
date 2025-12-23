import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys
import json
import datetime
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import ImageFolder
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModelForCausalLM

# =================配置区域=================
# 1. 基础配置
MODEL_ROOT = "fgclip2-base" 
DATA_ROOT = "./tiny-imagenet-200"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 202  # 固定随机种子

# 2. 训练超参数
BATCH_SIZE_EXTRACT = 64      # 提取特征时的 Batch Size
TRAIN_BATCH_SIZE = 256       # 训练 MLP 时的 Batch Size
LR = 1e-2                    # 初始学习率
EPOCHS = 200                 # Tiny-ImageNet 数据量大，100轮足够收敛
DROPOUT = 0.3                # 防止过拟合

# 3. 缓存路径 (注意：使用独立的文件夹，避免与CIFAR混淆)
CACHE_DIR = "./features_cache_tiny" 
TRAIN_FEAT_PATH = os.path.join(CACHE_DIR, "train_features.pt")
TRAIN_LABEL_PATH = os.path.join(CACHE_DIR, "train_labels.pt")
TEST_FEAT_PATH = os.path.join(CACHE_DIR, "val_features.pt") # 使用验证集作为测试集
TEST_LABEL_PATH = os.path.join(CACHE_DIR, "val_labels.pt")

# 4. 解决 Tokenizers 警告
os.environ["TOKENIZERS_PARALLELISM"] = "false"
# =========================================

# === 1. 固定随机种子 (确保可复现) ===
def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# === 2. 日志工具 ===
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

# === 3. 绘图工具 ===
def save_plots(train_losses, test_accs, save_dir):
    try: plt.style.use('seaborn-v0_8-darkgrid') 
    except: plt.style.use('ggplot')
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Loss 曲线
    ax1.plot(train_losses, label='Train Loss', color='tab:red')
    ax1.set_title('Training Loss')
    ax1.set_xlabel('Epoch')
    ax1.legend()
    
    # Top-1 Accuracy 曲线
    ax2.plot(test_accs, label='Top-1 Accuracy', color='tab:blue')
    ax2.set_title('Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'))
    plt.close()
    print(f"训练曲线已保存至 {save_dir}")

# === 4. 模型加载与特征提取 ===
def load_backbone():
    print(f"Loading FG-CLIP 2 from {MODEL_ROOT}...")
    processor = AutoImageProcessor.from_pretrained(MODEL_ROOT, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ROOT, trust_remote_code=True, local_files_only=True
    ).to(DEVICE).eval()
    return model, processor

def collate_fn(batch):
    # ImageFolder 返回的是 (PIL, label)
    images = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch])
    return images, labels

def extract_and_save(dataset, feat_path, label_path, desc):
    """ 提取特征并缓存 """
    backbone, processor = load_backbone()
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE_EXTRACT, shuffle=False, num_workers=4, collate_fn=collate_fn)
    
    all_features, all_labels = [], []
    print(f"--- {desc} ---")
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader):
            inputs = processor(images=images, return_tensors="pt").to(DEVICE)
            features = backbone.get_image_features(**inputs)
            # L2 归一化 (CLIP 标准操作)
            features = features / features.norm(p=2, dim=-1, keepdim=True)
            
            all_features.append(features.cpu())
            all_labels.append(labels)
            
    all_features = torch.cat(all_features)
    all_labels = torch.cat(all_labels)
    
    os.makedirs(CACHE_DIR, exist_ok=True)
    print(f"Saving features to {feat_path}...")
    torch.save(all_features, feat_path)
    torch.save(all_labels, label_path)
    
    del backbone, processor
    torch.cuda.empty_cache()
    return all_features, all_labels

def get_features():
    """ 智能缓存管理 """
    # 1. 训练集
    if os.path.exists(TRAIN_FEAT_PATH) and os.path.exists(TRAIN_LABEL_PATH):
        print("Found cached TRAIN features.")
        train_X, train_y = torch.load(TRAIN_FEAT_PATH), torch.load(TRAIN_LABEL_PATH)
    else:
        print("Extracting TRAIN features (this may take a while)...")
        train_dir = os.path.join(DATA_ROOT, 'train')
        if not os.path.exists(train_dir):
            raise FileNotFoundError(f"找不到训练集目录: {train_dir}")
        dataset = ImageFolder(train_dir, transform=None)
        train_X, train_y = extract_and_save(dataset, TRAIN_FEAT_PATH, TRAIN_LABEL_PATH, "Extracting Train")

    # 2. 验证集 (作为测试集)
    if os.path.exists(TEST_FEAT_PATH) and os.path.exists(TEST_LABEL_PATH):
        print("Found cached VAL features.")
        test_X, test_y = torch.load(TEST_FEAT_PATH), torch.load(TEST_LABEL_PATH)
    else:
        print("Extracting VAL features...")
        val_dir = os.path.join(DATA_ROOT, 'val')
        # 简单检查是否已格式化
        if not os.path.exists(val_dir) or not any(os.path.isdir(os.path.join(val_dir, d)) for d in os.listdir(val_dir)):
            raise RuntimeError("验证集未格式化！请先运行 format_tiny_val.py")
            
        dataset = ImageFolder(val_dir, transform=None)
        test_X, test_y = extract_and_save(dataset, TEST_FEAT_PATH, TEST_LABEL_PATH, "Extracting Val")
        
    return train_X, train_y, test_X, test_y

# === 5. MLP 分类头 ===
class MLPProbe(nn.Module):
    def __init__(self, input_dim, num_classes, dropout_rate=0.3):
        super().__init__()
        # 3层 MLP 结构，适配 Tiny-ImageNet 的难度
        self.net = nn.Sequential(
            # Layer 1
            nn.Linear(input_dim, 1024),
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            
            # Layer 2
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            
            # Layer 3 (Output)
            nn.Linear(512, num_classes) 
        )
        
    def forward(self, x):
        return self.net(x)

# === 6. 计算 Top-K 准确率 ===
def accuracy(output, target, topk=(1,)):
    """ 计算 Top-k 准确率 """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        # 获取前 k 个预测
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        # 检查预测是否包含正确标签
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res

def main():
    setup_seed(SEED)
    
    # 准备目录
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"TinyImageNet_MLP_{timestamp}"
    exp_dir = os.path.join("experiments", run_name)
    result_dir = os.path.join("result_tiny", run_name)
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)
    
    # 日志重定向
    sys.stdout = Logger(os.path.join(exp_dir, "train.log"))
    
    print(f"=== Experiment: {run_name} ===")
    
    # 1. 获取特征
    train_X, train_y, test_X, test_y = get_features()
    print(f"Data Loaded. Train: {train_X.shape}, Val: {test_X.shape}")
    
    # 2. 准备 DataLoader
    train_loader = DataLoader(TensorDataset(train_X, train_y), batch_size=TRAIN_BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(test_X, test_y), batch_size=TRAIN_BATCH_SIZE, shuffle=False)
    
    # 3. 初始化模型
    input_dim = train_X.shape[1]
    num_classes = 200 # Tiny-ImageNet 类别数
    probe = MLPProbe(input_dim, num_classes, dropout_rate=DROPOUT).to(DEVICE)
    
    optimizer = optim.AdamW(probe.parameters(), lr=LR, weight_decay=1e-4)
    # 使用余弦退火策略，让学习率随 Epoch 变化，有助于收敛
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()
    
    # 4. 训练循环
    history_loss = []
    history_acc1 = []
    best_acc1 = 0.0
    best_acc5 = 0.0 # 记录对应的 Top-5
    
    for epoch in range(EPOCHS):
        # --- Training ---
        probe.train()
        total_loss = 0
        for bx, by in train_loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = probe(bx)
            loss = criterion(outputs, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        scheduler.step() # 更新学习率
        avg_loss = total_loss / len(train_loader)
        history_loss.append(avg_loss)
        
        # --- Evaluation ---
        probe.eval()
        top1_sum = 0
        top5_sum = 0
        total_samples = 0
        
        with torch.no_grad():
            for bx, by in test_loader:
                bx, by = bx.to(DEVICE), by.to(DEVICE)
                outputs = probe(bx)
                
                # 计算 Top-1 和 Top-5
                acc1, acc5 = accuracy(outputs, by, topk=(1, 5))
                top1_sum += acc1.item() * by.size(0)
                top5_sum += acc5.item() * by.size(0)
                total_samples += by.size(0)
        
        epoch_acc1 = top1_sum / total_samples
        epoch_acc5 = top5_sum / total_samples
        history_acc1.append(epoch_acc1)
        
        # 保存最佳模型
        if epoch_acc1 > best_acc1:
            best_acc1 = epoch_acc1
            best_acc5 = epoch_acc5
            torch.save({
                'epoch': epoch,
                'state_dict': probe.state_dict(),
                'best_acc1': best_acc1,
                'best_acc5': best_acc5
            }, os.path.join(exp_dir, "best_checkpoint.pth"))
            
        # 打印日志
        if (epoch+1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | "
                  f"Top-1: {epoch_acc1:.2f}% | Top-5: {epoch_acc5:.2f}% "
                  f"(Best Top-1: {best_acc1:.2f}%)")
            
    print(f"\n=== Final Results ===")
    print(f"Best Top-1 Accuracy: {best_acc1:.2f}%")
    print(f"Best Top-5 Accuracy: {best_acc5:.2f}%")
    
    # 5. 保存结果
    results = {
        "best_top1": best_acc1,
        "best_top5": best_acc5,
        "epochs": EPOCHS,
        "history_loss": history_loss,
        "history_acc1": history_acc1
    }
    with open(os.path.join(result_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=4)
        
    save_plots(history_loss, history_acc1, result_dir)
    print("Done!")

if __name__ == "__main__":
    main()