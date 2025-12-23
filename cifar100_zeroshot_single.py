import torch
import os
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR100
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoTokenizer, AutoModelForCausalLM

os.environ["TOKENIZERS_PARALLELISM"] = "false"

# === 配置 ===
MODEL_ROOT = "fgclip2-base" 
BATCH_SIZE = 64
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ===========

def load_model():
    print(f"Loading FG-CLIP 2 from {MODEL_ROOT}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ROOT, trust_remote_code=True)
    image_processor = AutoImageProcessor.from_pretrained(MODEL_ROOT, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ROOT, trust_remote_code=True, local_files_only=True
    ).to(DEVICE).eval()
    return model, tokenizer, image_processor

def compute_single_prompt_features(model, tokenizer, class_names):
    """ 只使用单一模板计算特征 """
    print(f"Computing SINGLE prompt features for {len(class_names)} classes...")
    
    # === 关键修改：只用一个简单模板 ===
    template = "a photo of a {}." 
    prompts = [template.format(c.replace('_', ' ')) for c in class_names]
    
    inputs = tokenizer(prompts, padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(DEVICE)
    
    with torch.no_grad():
        try:
            text_features = model.get_text_features(**inputs)
        except TypeError:
            text_features = model.get_text_features(**inputs, walk_type="short")
            
    # L2 归一化
    text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
    return text_features

def collate_fn(batch):
    images = [item[0] for item in batch]
    labels = torch.tensor([item[1] for item in batch])
    return images, labels

def main():
    model, tokenizer, processor = load_model()
    dataset = CIFAR100(root="./data_cifar100", download=True, train=False)
    
    # 计算单一 Prompt 特征
    text_features = compute_single_prompt_features(model, tokenizer, dataset.classes)
    
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, collate_fn=collate_fn)
    
    correct = 0
    total = 0
    
    print("Start Single-Prompt Zero-shot evaluation...")
    for images, labels in tqdm(dataloader):
        labels = labels.to(DEVICE)
        inputs = processor(images=images, return_tensors="pt").to(DEVICE)
        
        with torch.no_grad():
            img_feats = model.get_image_features(**inputs)
            img_feats = img_feats / img_feats.norm(p=2, dim=-1, keepdim=True)
            
            # 计算相似度
            logits = img_feats @ text_features.T
            preds = logits.argmax(dim=1)
            
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            
    print(f"\nResult: CIFAR-100 Single-Prompt Accuracy: {100 * correct / total:.2f}%")

if __name__ == "__main__":
    main()