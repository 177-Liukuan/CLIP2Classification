# 导入PyTorch深度学习框架
import torch
# 导入操作系统接口模块，用于设置环境变量等
import os
# 导入PIL库用于图像处理，CIFAR100原始数据为PIL格式
from PIL import Image
# 导入PyTorch的数据加载器，用于批量读取数据
from torch.utils.data import DataLoader
# 导入torchvision中的CIFAR100数据集
from torchvision.datasets import CIFAR100
# 导入tqdm库，用于在循环中显示进度条
from tqdm import tqdm
# 从Hugging Face transformers库导入核心组件
from transformers import AutoImageProcessor, AutoTokenizer, AutoModelForCausalLM

# 解决 Tokenizers 并行警告 (放在 import 之后最前面)
# 原因：PyTorch的DataLoader多进程(num_workers>0)与HuggingFace Tokenizers的多线程并行可能会冲突导致死锁
# 设置为"false"表示禁用Tokenizers的并行，避免警告和潜在卡死
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# =================配置区域=================
# 模型路径，使用相对路径指向当前目录下的文件夹
MODEL_ROOT = "fgclip2-base" 
# 批处理大小，即一次推理处理多少张图片。显存不够时可调小（如16），显存充裕可调大（如64）
BATCH_SIZE = 64
# 设备选择：如果检测到NVIDIA显卡则使用cuda，否则使用cpu
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# =========================================

def load_model():
    """
    加载FG-CLIP 2模型、分词器和图像处理器
    """
    print(f"Loading FG-CLIP 2 from {MODEL_ROOT}...")
    
    # 加载分词器：负责将文本转换为模型能理解的数字Token
    # trust_remote_code=True：允许运行模型文件夹中的自定义Python代码（因为FG-CLIP 2不是官方标准结构）
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ROOT, trust_remote_code=True)
    
    # 加载图像处理器：负责将图片Resize、归一化并转为Tensor
    image_processor = AutoImageProcessor.from_pretrained(MODEL_ROOT, trust_remote_code=True)
    
    # 加载模型主体
    # local_files_only=True：强制只从本地加载，不尝试联网下载
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ROOT, 
        trust_remote_code=True, 
        local_files_only=True
    ).to(DEVICE).eval() # .to(DEVICE)将模型移入GPU，.eval()将模型设置为评估模式（关闭Dropout等）
    
    return model, tokenizer, image_processor

def get_cifar100_dataset():
    """
    加载CIFAR-100测试集
    """
    # root: 数据存放路径
    # download=True: 如果本地没有数据则自动下载
    # train=False: 加载测试集（Test Set），用于评估
    # 注意：这里不需要 transform 参数，因为我们要保留原始的 PIL Image 对象，
    # 后续交给 AutoImageProcessor 处理比手动 ToTensor 更稳妥
    dataset = CIFAR100(root="./data_cifar100", download=True, train=False)
    return dataset.classes, dataset

def make_prompts(class_names):
    """
    构造文本提示（Prompt Engineering）
    将简单的类别单词（如 'apple'）扩展为句子（如 'a photo of a apple.'）
    这有助于模型更好地理解语境，通常能提升Zero-shot准确率
    """
    # 英文 Prompt 模板
    templates = [f"a photo of a {label}." for label in class_names]
    return templates




# 你提供的增强模板列表
CIFAR_TEMPLATES = [
    'a photo of a {}.',
    'a photo of the hard to see {}.',
    'a low resolution photo of the {}.',
    'a rendering of a {}.',
    'a cropped photo of the {}.',
    'a photo of a hard to see {}.',
    'a photo of a dirty {}.',
    'a dark photo of the {}.',
    'a drawing of a {}.',
    'a photo of my {}.',
    'the plastic {}.',
    'a close-up photo of a {}.',
    'a painting of the {}.',
    'a painting of a {}.',
    'a pixelated photo of the {}.',
    'a cropped photo of a {}.',
    'a photo of one {}.',
    'a photo of a {}.',
    'a low resolution photo of a {}.',
    'a blurry photo of a {}.',
    'art of a {}.',
    'a sketch of the {}.',
    'a pixelated photo of a {}.',
    'a jpeg corrupted photo of the {}.',
    'a photo of the nice {}.',
    'art of the {}.',
    'a drawing of the {}.',
    'a photo of a small {}.',
]

def compute_text_embeddings_with_ensemble(model, tokenizer, class_names):
    """
    使用 Prompt Ensembling 计算文本特征
    """
    print(f"Computing ensembled text features for {len(class_names)} classes...")
    
    num_classes = len(class_names)
    num_templates = len(CIFAR_TEMPLATES)
    
    # 1. 构造所有 Prompt
    # 结果是一个巨大的列表，长度 = 100 * 28
    all_prompts = []
    for class_name in class_names:
        # 将下划线替换为空格，通常效果更好 (如 maple_tree -> maple tree)
        clean_name = class_name.replace('_', ' ')
        for template in CIFAR_TEMPLATES:
            all_prompts.append(template.format(clean_name))
            
    # 2. 分批计算特征 (防止一次性输入 2800 个句子爆显存)
    # FG-CLIP 2 的 tokenizer 可能有最大长度限制，分批处理更稳妥
    text_features_list = []
    batch_size = 500 # 每次处理 500 个句子
    
    with torch.no_grad():
        for i in range(0, len(all_prompts), batch_size):
            batch_prompts = all_prompts[i : i + batch_size]
            
            inputs = tokenizer(
                batch_prompts, 
                padding="max_length", 
                max_length=64, 
                truncation=True, 
                return_tensors="pt"
            ).to(DEVICE)
            
            try:
                batch_features = model.get_text_features(**inputs)
            except TypeError:
                batch_features = model.get_text_features(**inputs, walk_type="short")
            
            # 先不归一化，直接收集原始特征
            text_features_list.append(batch_features)
            
    # 拼接所有特征 [Total_Prompts, 768]
    all_features = torch.cat(text_features_list, dim=0)
    
    # 3. 变形并取平均 (关键步骤)
    # 将形状变为 [类别数, 模板数, 特征维度] -> [100, 28, 768]
    all_features = all_features.view(num_classes, num_templates, -1)
    
    # 在模板维度(dim=1)上取平均 -> [100, 768]
    # 这一步就把 28 个句子的特征融合成了 1 个更鲁棒的特征
    avg_text_features = all_features.mean(dim=1)
    
    # 4. 最后进行 L2 归一化
    # 归一化必须在平均之后做，这样才能保证最终向量在单位超球面上
    avg_text_features = avg_text_features / avg_text_features.norm(p=2, dim=-1, keepdim=True)
    
    return avg_text_features



# === 关键修复：自定义 Collate Function ===
def collate_fn(batch):
    """
    自定义的数据整理函数，传给DataLoader使用。
    DataLoader默认会将数据堆叠成Tensor，但它无法处理PIL Image对象，所以需要自定义。
    
    Args:
        batch: 一个列表，包含BATCH_SIZE个样本。每个样本是 (image, label) 元组。
               例如：[(PIL_Image_1, 0), (PIL_Image_2, 1), ...]
    Returns:
        images: PIL Image 组成的列表
        labels: 标签组成的 Tensor
    """
    # 提取batch中所有的图片，保持为 PIL Image 对象列表
    images = [item[0] for item in batch]
    # 提取batch中所有的标签，并将列表转换为 PyTorch Tensor
    labels = torch.tensor([item[1] for item in batch])
    return images, labels

def main():
    # 1. 加载模型及其组件
    model, tokenizer, image_processor = load_model()
    
    # 2. 准备数据
    # 获取类别名称列表和数据集对象
    class_names, dataset = get_cifar100_dataset()
    
    # === 关键修复：在 DataLoader 中使用 collate_fn ===
    # DataLoader负责多进程读取数据并打包成batch
    # collate_fn=collate_fn：告诉DataLoader使用我们上面定义的函数来打包数据，
    # 从而返回 [PIL, PIL, ...] 列表，而不是尝试报错的Tensor转换
    dataloader = DataLoader(
        dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, # 测试集不需要打乱顺序
        num_workers=4, # 使用4个子进程加载数据，加快速度
        collate_fn=collate_fn  # <--- 加上这一行，解决 TypeError
    )
    
    print(f"Preparing text features for {len(class_names)} classes...")
    
    # # 3. 预计算文本特征 (Text Features)
    # # 性能优化：文本特征只需要计算一次，不需要在遍历图片循环中重复计算
    # prompts = make_prompts(class_names)
    
    
    # # 文本预处理：分词、填充、截断
    # text_inputs = tokenizer(
    #     prompts, 
    #     padding="max_length", # 填充到最大长度
    #     max_length=64,        # 设定最大长度为64（CIFAR类别标签较短，无需196）
    #     truncation=True,      # 超长截断
    #     return_tensors="pt"   # 返回PyTorch Tensor格式
    # ).to(DEVICE) # 移入GPU
    
    # # torch.no_grad()：上下文管理器，表示接下来的计算不需要计算梯度
    # # 这能节省显存并加快推理速度
    # with torch.no_grad():
    #     try:
    #         # 尝试调用提取文本特征的方法
    #         text_features = model.get_text_features(**text_inputs)
    #     except TypeError:
    #         # 兼容性处理：如果源码要求传入 walk_type 参数（特定于FG-CLIP的参数）
    #         text_features = model.get_text_features(**text_inputs, walk_type="short")
        
    #     # 归一化文本特征 (L2 Norm)
    #     # 将特征向量长度变为1，这样后续的点积计算直接等于余弦相似度
    #     # dim=-1：在最后一个维度（特征维度）上进行归一化
    #     text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)

    # 不再调用 make_prompts，直接调用上面定义的新函数
    # 这一步返回的已经是 [100, 768] 的优质特征了
    text_features = compute_text_embeddings_with_ensemble(model, tokenizer, class_names)

    print("Start evaluating on CIFAR-100...")
    
    # 4. 循环预测
    correct = 0 # 记录预测正确的数量
    total = 0   # 记录总样本数
    
    # 使用tqdm显示进度条
    # 这里的 batch_images 现在是由 collate_fn 返回的 list of PIL Images
    for batch_images, batch_labels in tqdm(dataloader):
        # 将标签移入GPU，以便后续计算正确率
        batch_labels = batch_labels.to(DEVICE)
        
        # 图像预处理：AutoImageProcessor 能够完美处理 list of PIL Images
        # 它会自动进行 Resize (到224或更大)、归一化等操作，并转为Tensor
        image_inputs = image_processor(images=batch_images, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            # 提取图像特征 [Batch_Size, Feature_Dim]
            image_features = model.get_image_features(**image_inputs)
            
            # 归一化图像特征，同样为了余弦相似度计算
            image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
            
            # 5. 计算相似度 [Batch_Size, 100]
            # 矩阵乘法：(B, D) @ (D, 100) -> (B, 100)
            # 结果 logits 的每一行代表一张图片与100个类别文本的相似度分数
            logits = image_features @ text_features.T
            
            # 6. 获取预测结果
            # argmax(dim=1)：在每一行中找到最大值的索引，即最相似的类别ID
            preds = logits.argmax(dim=1)
            
            # 统计
            # (preds == batch_labels) 生成布尔Tensor，.sum()计算True的个数
            correct += (preds == batch_labels).sum().item()
            # 累加当前batch的样本数
            total += batch_labels.size(0)

    # 7. 输出结果
    # 计算百分比准确率
    acc = 100 * correct / total
    print(f"\nResult: CIFAR-100 Zero-shot Accuracy: {acc:.2f}%")

# 程序入口：当脚本被直接运行时执行 main()
if __name__ == "__main__":
    main()