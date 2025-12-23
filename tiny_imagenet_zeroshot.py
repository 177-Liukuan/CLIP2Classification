import torch
import os
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoTokenizer, AutoModelForCausalLM

# 解决 Tokenizers 并行警告
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# =================配置区域=================
MODEL_ROOT = "fgclip2-base" 
BATCH_SIZE = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
DATA_ROOT = "./tiny-imagenet-200" 
# =========================================

# Prompt 模板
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
    print(f"Loading FG-CLIP 2 from {MODEL_ROOT}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ROOT, trust_remote_code=True)
    image_processor = AutoImageProcessor.from_pretrained(MODEL_ROOT, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ROOT, trust_remote_code=True, local_files_only=True
    ).to(DEVICE).eval()
    return model, tokenizer, image_processor

def get_id_to_name_map():
    """
    只负责加载 ID (n02124075) 到 英文名 (Egyptian cat) 的映射字典
    """
    words_path = os.path.join(DATA_ROOT, 'words.txt')
    id_to_name = {}
    with open(words_path, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                # 提取第一个名字，并去掉可能的下划线
                clean_name = parts[1].split(',')[0].strip()
                id_to_name[parts[0]] = clean_name
    return id_to_name

def compute_text_embeddings_aligned(model, tokenizer, dataset_classes, id_to_name):
    """ 
    关键修正：根据 dataset.classes (ImageFolder的顺序) 来生成文本特征 
    """
    print(f"Computing aligned text features for {len(dataset_classes)} classes...")
    
    # 1. 按顺序构建 Class Names 列表
    ordered_names = []
    
    # Debug: 打印前3个类别，检查是否对齐
    print("\n--- Alignment Check (First 3 classes) ---")
    for i in range(3):
        wnid = dataset_classes[i] # 比如 n01443537
        name = id_to_name.get(wnid, wnid)
        print(f"Index {i}: ID={wnid} -> Name={name}")
        ordered_names.append(name)
    print("---------------------------------------\n")
    
    # 继续构建剩下的
    for i in range(3, len(dataset_classes)):
        wnid = dataset_classes[i]
        name = id_to_name.get(wnid, wnid) # 如果查不到名字，就用ID代替防止报错
        ordered_names.append(name)

    # 2. 生成 Prompts
    all_prompts = []
    for name in ordered_names:
        for t in TEMPLATES:
            all_prompts.append(t.format(name))
            
    # 3. 计算特征
    text_features_list = []
    batch_size = 500
    
    with torch.no_grad():
        for i in range(0, len(all_prompts), batch_size):
            batch = all_prompts[i:i+batch_size]
            inputs = tokenizer(batch, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(DEVICE)
            try:
                feats = model.get_text_features(**inputs)
            except TypeError:
                feats = model.get_text_features(**inputs, walk_type="short")
            text_features_list.append(feats)
            
    all_features = torch.cat(text_features_list, dim=0)
    # [200, 28, 768] -> mean -> [200, 768]
    all_features = all_features.view(len(dataset_classes), len(TEMPLATES), -1).mean(dim=1)
    all_features = all_features / all_features.norm(p=2, dim=-1, keepdim=True)
    
    return all_features

def collate_fn(batch):
    images = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch])
    return images, labels

def main():
    # 1. 加载模型
    model, tokenizer, processor = load_model()
    
    # 2. 加载字典
    id_to_name = get_id_to_name_map()
    
    # 3. 关键修正：先加载 Dataset，获取它认定的 classes 顺序
    print("Loading Validation Dataset to determine class order...")
    val_dataset = ImageFolder(root=os.path.join(DATA_ROOT, 'val'), transform=None)
    
    # val_dataset.classes 会自动包含按字母排序的文件夹名 ['n01443537', 'n01629819', ...]
    dataset_classes = val_dataset.classes
    
    # 4. 根据这个顺序生成文本特征
    text_features = compute_text_embeddings_aligned(model, tokenizer, dataset_classes, id_to_name)
    
    # 5. 创建 DataLoader
    dataloader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, collate_fn=collate_fn)
    
    correct = 0
    total = 0
    
    print("Start Zero-shot evaluation on Tiny-ImageNet...")
    for images, labels in tqdm(dataloader):
        labels = labels.to(DEVICE)
        inputs = processor(images=images, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            img_feats = model.get_image_features(**inputs)
            img_feats = img_feats / img_feats.norm(p=2, dim=-1, keepdim=True)
            
            logits = img_feats @ text_features.T
            preds = logits.argmax(dim=1)
            
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
    print(f"\nTiny-ImageNet Zero-shot Accuracy: {100 * correct / total:.2f}%")

if __name__ == "__main__":
    main()