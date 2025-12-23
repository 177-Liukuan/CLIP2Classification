import torch
import torch.nn as nn
import torch.optim as optim
import os
import sys
import json
import random
import datetime
import argparse
import logging
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import subprocess  # 用于调用 nvidia-smi
import matplotlib

from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import CIFAR100
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
from transformers import AutoImageProcessor, AutoModelForCausalLM

# 设置后端，防止在服务器上报错
matplotlib.use('Agg')

# 解决 Tokenizers 并行警告
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ================= 1. GPU 监控与工具函数 =================


def get_args():
    parser = argparse.ArgumentParser(
        description="FG-CLIP 2 MLP Probe Training (Multi-GPU 5090 Edition)")

    # 路径参数
    parser.add_argument("--model_root", type=str,
                        default="fgclip2-base", help="Path to FG-CLIP 2 model")
    parser.add_argument("--data_root", type=str,
                        default="./data_cifar100", help="Path to CIFAR100 data")
    parser.add_argument("--cache_dir", type=str,
                        default="./features_cache", help="Path to feature cache")
    parser.add_argument("--output_dir", type=str,
                        default="./experiments", help="Path to save results")

    # 训练参数 (针对 8x 5090 进行了扩大)
    # 提取特征时，每张卡处理 64 张，总共 512
    parser.add_argument("--batch_size_extract", type=int, default=512,
                        help="Global Batch size for feature extraction")
    # 训练 MLP 时，为了利用并行计算，增大 Batch Size
    parser.add_argument("--batch_size_train", type=int,
                        default=2048, help="Global Batch size for MLP training")
    # Batch Size 变大，学习率通常需要线性增加
    parser.add_argument("--lr", type=float, default=5e-3,
                        help="Learning rate (Scaled for large batch)")
    parser.add_argument("--epochs", type=int, default=150,
                        help="Training epochs")
    parser.add_argument("--seed", type=int, default=2025, help="Random seed")
    parser.add_argument("--dropout", type=float,
                        default=0.1, help="Dropout rate")
    parser.add_argument("--label_smoothing", type=float,
                        default=0.1, help="Label smoothing factor")

    return parser.parse_args()


def log_gpu_stats(logger):
    """ 调用 nvidia-smi 获取并打印所有 GPU 的实时状态 """
    try:
        # 查询 GPU 索引、名称、利用率、显存使用、温度
        result = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu',
             '--format=csv,noheader,nounits'],
            encoding='utf-8'
        )
        logger.info("\n" + "="*60)
        logger.info(
            f"{'GPU':<5} {'Name':<25} {'Util(%)':<10} {'Mem(MB)':<15} {'Temp(C)':<8}")
        logger.info("-" * 60)

        lines = result.strip().split('\n')
        for line in lines:
            idx, name, util, mem_used, mem_total, temp = [
                x.strip() for x in line.split(',')]
            mem_info = f"{mem_used}/{mem_total}"
            logger.info(
                f"{idx:<5} {name[:24]:<25} {util:<10} {mem_info:<15} {temp:<8}")
        logger.info("="*60 + "\n")
    except Exception as e:
        logger.warning(f"Could not fetch GPU stats: {e}")


def setup_logger(save_dir):
    log_format = '%(asctime)s - %(levelname)s - %(message)s'
    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        handlers=[
            logging.FileHandler(os.path.join(save_dir, "train.log")),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__)


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def save_plots(train_losses, test_accs, test_accs5, y_true, y_pred, save_dir):
    plt.style.use(
        'seaborn-v0_8-darkgrid' if 'seaborn-v0_8-darkgrid' in plt.style.available else 'ggplot')

    # 训练曲线
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    ax1.plot(train_losses, label='Train Loss', color='tab:red')
    ax1.set_title('Training Loss')
    ax1.legend()

    ax2.plot(test_accs, label='Top-1 Acc', color='tab:blue')
    ax2.plot(test_accs5, label='Top-5 Acc', color='tab:green', linestyle='--')
    ax2.set_title('Test Accuracy')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'training_curves.png'))
    plt.close()

    # 混淆矩阵
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(20, 18))
    sns.heatmap(cm, annot=False, fmt='d', cmap='Blues',
                xticklabels=False, yticklabels=False)
    plt.title('CIFAR-100 Confusion Matrix')
    plt.savefig(os.path.join(save_dir, 'confusion_matrix.png'))
    plt.close()

# ================= 2. 数据处理 (多卡优化版) =================


def load_backbone(model_root):
    """ 加载模型并包装 DataParallel """
    logger = logging.getLogger(__name__)
    logger.info(f"Loading FG-CLIP 2 from {model_root}...")

    processor = AutoImageProcessor.from_pretrained(
        model_root, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_root, trust_remote_code=True, local_files_only=True
    )

    # === 关键修改：多卡包装 ===
    if torch.cuda.device_count() > 1:
        logger.info(
            f"⚡ Using {torch.cuda.device_count()} GPUs for Backbone Inference!")
        model = nn.DataParallel(model)

    model = model.to("cuda").eval()
    return model, processor


def extract_features(dataset, model_root, batch_size, desc):
    """ 多卡并行提取特征 """
    backbone, processor = load_backbone(model_root)

    # 增加 num_workers 以避免 CPU 成为 8 张 5090 的瓶颈
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=16, pin_memory=True, collate_fn=lambda x: (x, None)
    )

    # 重写 dataloader 遍历逻辑
    loader = DataLoader(dataset, batch_size=batch_size,
                        shuffle=False, num_workers=16, pin_memory=True)

    all_features, all_labels = [], []
    logger = logging.getLogger(__name__)

    # 打印一次 GPU 状态，确认加载情况
    log_gpu_stats(logger)

    with torch.no_grad():
        for images, labels in tqdm(loader, desc=desc):
            # 将输入数据移到主 GPU (cuda:0)，DataParallel 会自动分发到其他卡
            inputs = processor(images=images, return_tensors="pt").to("cuda")

            # 多卡推理
            features = backbone.module.get_image_features(**inputs) if isinstance(
                backbone, nn.DataParallel) else backbone.get_image_features(**inputs)

            # 归一化
            features = features / features.norm(p=2, dim=-1, keepdim=True)

            all_features.append(features.cpu())
            all_labels.append(labels)

    del backbone, processor
    torch.cuda.empty_cache()
    return torch.cat(all_features), torch.cat(all_labels)


def get_data(args):
    os.makedirs(args.cache_dir, exist_ok=True)
    train_feat_path = os.path.join(args.cache_dir, "train_features.pt")
    train_label_path = os.path.join(args.cache_dir, "train_labels.pt")
    test_feat_path = os.path.join(args.cache_dir, "test_features.pt")
    test_label_path = os.path.join(args.cache_dir, "test_labels.pt")

    if os.path.exists(train_feat_path):
        logging.info("Loading cached TRAIN features...")
        train_X, train_y = torch.load(
            train_feat_path), torch.load(train_label_path)
    else:
        logging.info("Extracting TRAIN features...")
        train_set = CIFAR100(root=args.data_root, download=True, train=True)
        train_X, train_y = extract_features(
            train_set, args.model_root, args.batch_size_extract, "Extract Train")
        torch.save(train_X, train_feat_path)
        torch.save(train_y, train_label_path)

    if os.path.exists(test_feat_path):
        logging.info("Loading cached TEST features...")
        test_X, test_y = torch.load(
            test_feat_path), torch.load(test_label_path)
    else:
        logging.info("Extracting TEST features...")
        test_set = CIFAR100(root=args.data_root, download=True, train=False)
        test_X, test_y = extract_features(
            test_set, args.model_root, args.batch_size_extract, "Extract Test")
        torch.save(test_X, test_feat_path)
        torch.save(test_y, test_label_path)

    return train_X, train_y, test_X, test_y

# ================= 3. 模型定义 =================


class DynamicMLPProbe(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dims=[1024, 512], dropout_rate=0.1):
        super().__init__()
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.GELU(),
                nn.Dropout(p=dropout_rate)
            ])
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)

# ================= 4. 训练与验证逻辑 =================


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    # 增加日志频率计数
    steps = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        steps += 1

    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    top1_sum, top5_sum, total = 0, 0, 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            output = model(x)
            acc1, acc5 = accuracy(output, y, topk=(1, 5))
            top1_sum += acc1.item() * y.size(0)
            top5_sum += acc5.item() * y.size(0)
            total += y.size(0)
            all_preds.extend(output.argmax(dim=1).cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    return (top1_sum / total), (top5_sum / total), all_preds, all_labels

# ================= 5. 主程序 =================


def main():
    args = get_args()
    setup_seed(args.seed)

    # 路径管理
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"MultiGPU_MLP_BS{args.batch_size_train}_{timestamp}"
    save_dir = os.path.join(args.output_dir, run_name)
    os.makedirs(save_dir, exist_ok=True)

    logger = setup_logger(save_dir)
    logger.info(f"🚀 Start Multi-GPU Experiment: {run_name}")
    logger.info(f"GPUs Available: {torch.cuda.device_count()} x RTX 5090")

    # 1. 获取数据
    train_X, train_y, test_X, test_y = get_data(args)

    # 2. 准备 DataLoader (增大 Batch Size 以喂饱 8 卡)
    train_loader = DataLoader(TensorDataset(
        train_X, train_y), batch_size=args.batch_size_train, shuffle=True, pin_memory=True, num_workers=8)
    test_loader = DataLoader(TensorDataset(
        test_X, test_y), batch_size=args.batch_size_train, shuffle=False, pin_memory=True, num_workers=8)

    # 3. 初始化 MLP
    model = DynamicMLPProbe(
        input_dim=train_X.shape[1],
        num_classes=100,
        hidden_dims=[2048, 1024, 512],  # 加深加宽网络，因为算力过剩
        dropout_rate=args.dropout
    )

    # === 关键修改：训练时的多卡包装 ===
    if torch.cuda.device_count() > 1:
        logger.info(
            f"⚡ Training MLP on {torch.cuda.device_count()} GPUs using DataParallel")
        model = nn.DataParallel(model)
    model = model.to("cuda")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)

    # 4. 训练循环
    history = {'train_loss': [], 'test_acc1': [], 'test_acc5': []}
    best_acc = 0.0

    logger.info("Starting training...")
    for epoch in range(args.epochs):
        loss = train_one_epoch(model, train_loader,
                               criterion, optimizer, "cuda")
        scheduler.step()

        acc1, acc5, _, _ = evaluate(model, test_loader, "cuda")

        history['train_loss'].append(loss)
        history['test_acc1'].append(acc1)
        history['test_acc5'].append(acc5)

        if acc1 > best_acc:
            best_acc = acc1
            # DataParallel 保存时要用 model.module.state_dict()
            state_dict = model.module.state_dict() if isinstance(
                model, nn.DataParallel) else model.state_dict()
            torch.save({
                'epoch': epoch,
                'state_dict': state_dict,
                'best_acc': best_acc,
                'args': vars(args)
            }, os.path.join(save_dir, "best_checkpoint.pth"))

        # 每 10 个 Epoch 打印一次详细 GPU 状态
        if (epoch + 1) % 10 == 0 or epoch == 0:
            logger.info(
                f"Epoch {epoch+1}/{args.epochs} | Loss: {loss:.4f} | Top-1: {acc1:.2f}% | Top-5: {acc5:.2f}%")
            log_gpu_stats(logger)  # <--- 实时打印 GPU 利用率

    # 5. 最终评估
    logger.info(f"🏆 Best Top-1 Accuracy: {best_acc:.2f}%")

    # 加载最佳模型 (注意 DataParallel 的 key 匹配)
    best_ckpt = torch.load(os.path.join(save_dir, "best_checkpoint.pth"))
    if isinstance(model, nn.DataParallel):
        model.module.load_state_dict(best_ckpt['state_dict'])
    else:
        model.load_state_dict(best_ckpt['state_dict'])

    _, _, preds, labels = evaluate(model, test_loader, "cuda")
    save_plots(history['train_loss'], history['test_acc1'],
               history['test_acc5'], labels, preds, save_dir)

    with open(os.path.join(save_dir, "metrics.json"), "w") as f:
        json.dump(history, f)

    logger.info("Experiment Finished.")


if __name__ == "__main__":
    main()
