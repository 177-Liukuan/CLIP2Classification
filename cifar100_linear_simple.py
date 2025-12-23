# 导入PyTorch深度学习框架核心库
import torch
# 导入神经网络模块，包含层、损失函数等
import torch.nn as nn
# 导入优化器模块，包含Adam、SGD等
import torch.optim as optim
# 导入操作系统接口模块，用于路径处理、环境变量设置等
import os

# === 新增：导入绘图和评估库 ===
# 导入Matplotlib绘图库，用于绘制训练曲线
import matplotlib.pyplot as plt
# 导入Seaborn库，用于绘制更美观的统计图形（如热力图）
import seaborn as sns
# 从Scikit-learn导入混淆矩阵计算工具，用于评估分类性能
from sklearn.metrics import confusion_matrix
# 导入Numpy库，用于数值计算和数组操作
import numpy as np
# ===========================

# === 新增：工程化所需的库 ===
# 导入datetime模块，用于生成时间戳
import datetime
# 导入json模块，用于保存配置和实验结果为JSON格式
import json
# 导入shutil模块，用于高级文件操作（如复制、移动文件），本代码中虽未直接使用但常用于备份代码
import shutil
# 导入sys模块，这里主要用于重定向标准输出（print）到日志文件
import sys
# ===========================

# 导入PyTorch的数据加载工具
from torch.utils.data import DataLoader, TensorDataset
# 导入CIFAR100数据集
from torchvision.datasets import CIFAR100
# 导入tqdm库，用于显示循环的进度条
from tqdm import tqdm
# 从Transformers库导入处理图像和文本模型所需的类
from transformers import AutoImageProcessor, AutoModelForCausalLM
import random # 导入random库用于设置随机种子

# 解决 Tokenizers 并行警告
# 设置环境变量，禁用Tokenizers库的并行处理，防止与PyTorch DataLoader的多进程冲突导致死锁
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# =================配置区域=================
# 定义FG-CLIP 2模型的基础路径（相对路径）
MODEL_ROOT = "fgclip2-base" 
# 特征提取时的批大小（Batch Size），不涉及梯度计算，可设大一点
BATCH_SIZE = 64      
# 训练MLP时的批大小，数据已在显存/内存中，可设较大以稳定梯度
TRAIN_BATCH_SIZE = 256 
# 初始学习率（Learning Rate），控制参数更新的步长
LR = 1e-3
# 训练轮数（Epochs），因为只是训练轻量级MLP，且特征已固定，可以多跑几轮
EPOCHS = 250         
# 设备选择：如果有NVIDIA显卡则使用CUDA，否则使用CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 定义特征缓存的文件夹路径
CACHE_DIR = "./features_cache"
# 定义训练集特征和标签的保存路径
TRAIN_FEAT_PATH = os.path.join(CACHE_DIR, "train_features.pt")
TRAIN_LABEL_PATH = os.path.join(CACHE_DIR, "train_labels.pt")
# 定义测试集特征和标签的保存路径
TEST_FEAT_PATH = os.path.join(CACHE_DIR, "test_features.pt")
TEST_LABEL_PATH = os.path.join(CACHE_DIR, "test_labels.pt")
# =========================================

# === 新增：简单的日志打印类 ===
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
# ===========================

# === [修改]：可视化绘图函数，增加 Top-5 曲线 ===
def save_plots(train_losses, test_accs, test_accs5, y_true, y_pred, class_names, save_dir):
    """
    绘制并保存训练曲线和混淆矩阵
    Args:
        train_losses: 训练过程中的Loss列表
        test_accs: 测试过程中的 Top-1 准确率列表
        test_accs5: [新增] 测试过程中的 Top-5 准确率列表
        ...
    """
    # 1. 设置绘图风格
    try:
        plt.style.use('seaborn-v0_8-darkgrid') 
    except:
        plt.style.use('ggplot') 
    
    # 2. 绘制 Loss 和 Accuracy 曲线
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # === 绘制 Loss 曲线 ===
    ax1.plot(train_losses, label='Train Loss', color='tab:red')
    ax1.set_title('Training Loss per Epoch')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    # === [修改] 绘制 Accuracy 曲线 (Top-1 和 Top-5) ===
    ax2.plot(test_accs, label='Top-1 Accuracy', color='tab:blue')
    ax2.plot(test_accs5, label='Top-5 Accuracy', color='tab:green', linestyle='--') # 新增 Top-5
    ax2.set_title('Test Accuracy per Epoch')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy (%)')
    ax2.legend()
    
    plt.tight_layout()
    plot_path = os.path.join(save_dir, 'training_curves.png')
    plt.savefig(plot_path)
    print(f"已保存训练曲线图至 {plot_path}")
    plt.close()

    # 3. 绘制混淆矩阵 (保持不变)
    print("正在计算混淆矩阵...")
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(20, 18)) 
    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues', 
                xticklabels=False, yticklabels=False) 
    
    plt.title('CIFAR-100 Confusion Matrix (Predicted vs True)')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    cm_path = os.path.join(save_dir, 'confusion_matrix.png')
    plt.savefig(cm_path)
    print(f"已保存混淆矩阵图至 {cm_path}")
    plt.close()

def load_backbone():
    """ 加载 FG-CLIP 2 的骨干网络 """
    print(f"Loading FG-CLIP 2 Backbone from {MODEL_ROOT}...")
    image_processor = AutoImageProcessor.from_pretrained(MODEL_ROOT, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ROOT, 
        trust_remote_code=True, 
        local_files_only=True   
    ).to(DEVICE).eval() 
    return model, image_processor

def get_cifar100_datasets():
    """ 下载并加载 CIFAR-100 数据集 """
    train_set = CIFAR100(root="./data_cifar100", download=True, train=True)
    test_set = CIFAR100(root="./data_cifar100", download=True, train=False)
    return train_set, test_set

def collate_fn(batch):
    """ 自定义的数据整理函数 """
    images = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch])
    return images, labels

def extract_and_save(dataset, feat_path, label_path, desc="Extracting"):
    """ 提取特征并保存到磁盘 """
    backbone, processor = load_backbone()
    
    dataloader = DataLoader(
        dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=4, 
        collate_fn=collate_fn
    )
    
    all_features = []
    all_labels = []
    
    print(f"--- {desc} ---")
    with torch.no_grad():
        for images, labels in tqdm(dataloader):
            inputs = processor(images=images, return_tensors="pt").to(DEVICE)
            features = backbone.get_image_features(**inputs)
            features = features / features.norm(p=2, dim=-1, keepdim=True)
            
            all_features.append(features.cpu())
            all_labels.append(labels)
            
    all_features = torch.cat(all_features)
    all_labels = torch.cat(all_labels)
    
    os.makedirs(CACHE_DIR, exist_ok=True)
    
    print(f"Saving features to {feat_path}...")
    torch.save(all_features, feat_path)
    torch.save(all_labels, label_path)
    
    del backbone
    del processor
    torch.cuda.empty_cache()
    
    return all_features, all_labels

def get_features():
    """ 智能特征获取逻辑 """
    if os.path.exists(TRAIN_FEAT_PATH) and os.path.exists(TRAIN_LABEL_PATH):
        print("Found cached TRAIN features, loading from disk...")
        train_X = torch.load(TRAIN_FEAT_PATH)
        train_y = torch.load(TRAIN_LABEL_PATH)
    else:
        print("Cache miss. Extracting TRAIN features...")
        train_set, _ = get_cifar100_datasets() 
        train_X, train_y = extract_and_save(train_set, TRAIN_FEAT_PATH, TRAIN_LABEL_PATH, "Extracting Train")

    if os.path.exists(TEST_FEAT_PATH) and os.path.exists(TEST_LABEL_PATH):
        print("Found cached TEST features, loading from disk...")
        test_X = torch.load(TEST_FEAT_PATH)
        test_y = torch.load(TEST_LABEL_PATH)
    else:
        print("Cache miss. Extracting TEST features...")
        _, test_set = get_cifar100_datasets()
        test_X, test_y = extract_and_save(test_set, TEST_FEAT_PATH, TEST_LABEL_PATH, "Extracting Test")
        
    return train_X, train_y, test_X, test_y

# # === 多层感知机 (MLP) 探测头 ===
# class MLPProbe(nn.Module):
#     def __init__(self, input_dim, num_classes, hidden_dim1=512, hidden_dim2 = 512, hidden_dim3=256, dropout_rate=0.5):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Linear(input_dim, hidden_dim1),
#             nn.BatchNorm1d(hidden_dim1), 
#             nn.ReLU(),
#             nn.Dropout(p=dropout_rate), 
            
#             nn.Linear(hidden_dim1, hidden_dim2),
#             nn.BatchNorm1d(hidden_dim2),
#             nn.ReLU(),
#             nn.Dropout(p=dropout_rate),

#             nn.Linear(hidden_dim2, hidden_dim3),
#             nn.BatchNorm1d(hidden_dim3),
#             nn.ReLU(),
#             nn.Dropout(p=dropout_rate),
            
#             nn.Linear(hidden_dim3, num_classes)
#         )
        
#     def forward(self, x):
#         return self.net(x)

class LinearProbe(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        # [核心修改]：只有一层全连接，没有 BatchNorm，没有 ReLU，没有 Dropout
        self.net = nn.Linear(input_dim, num_classes)
        
    def forward(self, x):
        return self.net(x)

        
def setup_seed(seed):
    """ 固定所有可能的随机种子 """
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True 
    torch.backends.cudnn.benchmark = False    

# === [新增]：通用 Top-K 准确率计算函数 ===
def accuracy(output, target, topk=(1,)):
    """
    Computes the accuracy over the k top predictions for the specified values of k
    """
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        # 获取前 K 个预测值的索引
        # output: [batch_size, num_classes]
        # pred: [batch_size, maxk]
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t() # 转置为 [maxk, batch_size]
        
        # 将 target 扩展为 [maxk, batch_size] 并与 pred 比较
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            # 取前 k 行，计算 True 的总数
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            # 计算百分比
            res.append(correct_k.mul_(100.0 / batch_size))
        return res # 返回 [Top1_acc, Top5_acc, ...]

def main():
    setup_seed(2025)
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"MLP_lr{LR}_bs{TRAIN_BATCH_SIZE}_ep{EPOCHS}_{timestamp}"
    
    exp_dir = os.path.join("experiments", run_name)      
    result_dir = os.path.join("result_cifar100", run_name) 
    
    os.makedirs(exp_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)
    
    log_file = os.path.join(exp_dir, "train.log")
    sys.stdout = Logger(log_file)
    
    print(f"=== Experiment Started: {run_name} ===")
    print(f"Checkpoints will be saved to: {exp_dir}")
    print(f"Results will be saved to: {result_dir}")
    
    config = {
        "MODEL_ROOT": MODEL_ROOT,
        "BATCH_SIZE_EXTRACT": BATCH_SIZE,
        "TRAIN_BATCH_SIZE": TRAIN_BATCH_SIZE,
        "LR": LR,
        "EPOCHS": EPOCHS,
        "DEVICE": DEVICE,
        "MLP_Structure": "3-Layer MLP",
        "Hidden_Dims": [1024, 512, 256],
        "Dropout": 0.2
    }
    with open(os.path.join(exp_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=4)
    print("\n--- Hyperparameters ---")
    print(json.dumps(config, indent=4))
    print("-----------------------")

    train_X, train_y, test_X, test_y = get_features()
    
    print(f"\nData Ready! Train shape: {train_X.shape}, Test shape: {test_X.shape}")
    print("Now training Linear Probe (Backbone is NOT in memory)...")
    
    input_dim = train_X.shape[1]
    num_classes = 100

    #probe = MLPProbe(input_dim, num_classes, hidden_dim1=1024, dropout_rate=0.2).to(DEVICE)
    probe = LinearProbe(input_dim, num_classes).to(DEVICE)
    
    optimizer = optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    criterion = nn.CrossEntropyLoss()
    
    train_loader = DataLoader(
        TensorDataset(train_X, train_y), 
        batch_size=TRAIN_BATCH_SIZE, 
        shuffle=True 
    )
    test_loader = DataLoader(
        TensorDataset(test_X, test_y), 
        batch_size=TRAIN_BATCH_SIZE, 
        shuffle=False 
    )
    
    history_train_loss = [] 
    history_test_acc = []    # 记录 Top-1
    history_test_acc5 = []   # [新增] 记录 Top-5

    best_acc = 0.0 
    
    for epoch in range(EPOCHS):
        probe.train()
        total_loss = 0 
        
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = probe(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        scheduler.step() # [新增] 别忘了更新 Scheduler

        avg_loss = total_loss / len(train_loader)
        history_train_loss.append(avg_loss) 

        # === 评估阶段 ===
        probe.eval()
        top1_sum = 0
        top5_sum = 0
        total_samples = 0
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
                outputs = probe(batch_x)
                
                # [修改] 使用新的 accuracy 函数计算 Top-1 和 Top-5
                acc1, acc5 = accuracy(outputs, batch_y, topk=(1, 5))
                
                # 累加
                top1_sum += acc1.item() * batch_y.size(0)
                top5_sum += acc5.item() * batch_y.size(0)
                total_samples += batch_y.size(0)
        
        # 计算整个 Test Set 的平均准确率
        epoch_acc1 = top1_sum / total_samples
        epoch_acc5 = top5_sum / total_samples
        
        history_test_acc.append(epoch_acc1)
        history_test_acc5.append(epoch_acc5) # [新增]

        if epoch_acc1 > best_acc:
            best_acc = epoch_acc1
            ckpt_path = os.path.join(exp_dir, "best_checkpoint.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': probe.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_acc': best_acc,
                'best_acc5': epoch_acc5, # 保存对应的 Top-5
                'config': config
            }, ckpt_path)
        
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | "
                  f"Top-1: {epoch_acc1:.2f}% | Top-5: {epoch_acc5:.2f}% "
                  f"(Best Top-1: {best_acc:.2f}%)")

    print(f"\nFinal Linear Probing Accuracy: Top-1 {best_acc:.2f}%")

    print("\nGenerating visualizations and saving results...")
    probe.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(DEVICE)
            outputs = probe(batch_x)
            preds = outputs.argmax(dim=1).cpu().numpy()
            labels = batch_y.numpy()
            
            all_preds.extend(preds)
            all_labels.extend(labels)
    
    final_metrics = {
        "final_top1_accuracy": epoch_acc1,
        "final_top5_accuracy": epoch_acc5,
        "best_top1_accuracy": best_acc,
        "final_loss": avg_loss,
        "epochs_trained": EPOCHS,
        "training_history_loss": history_train_loss, 
        "training_history_acc1": history_test_acc,
        "training_history_acc5": history_test_acc5 # [新增]
    }
    with open(os.path.join(result_dir, "final_metrics.json"), "w") as f:
        json.dump(final_metrics, f, indent=4)
    print(f"Metrics saved to {os.path.join(result_dir, 'final_metrics.json')}")

    _, test_set_obj = get_cifar100_datasets() 
    # [修改] 传递 Top-5 历史记录给绘图函数
    save_plots(history_train_loss, history_test_acc, history_test_acc5, all_labels, all_preds, test_set_obj.classes, result_dir)

    print("\n=== Experiment Finished Successfully ===")

if __name__ == "__main__":
    main()