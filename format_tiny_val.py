import os

# === 请确保这个路径指向你的 tiny-imagenet-200 文件夹 ===
# 如果你的结构是 /.../my_homework/tiny-imagenet-200，则保持下面不变
DATA_ROOT = "./tiny-imagenet-200" 
VAL_DIR = os.path.join(DATA_ROOT, 'val')
IMAGES_DIR = os.path.join(VAL_DIR, 'images')
ANNOTATION_FILE = os.path.join(VAL_DIR, 'val_annotations.txt')

def format_val():
    # 1. 检查是否已经格式化过
    if not os.path.exists(IMAGES_DIR):
        # 检查是否已经有子文件夹
        subdirs = [d for d in os.listdir(VAL_DIR) if os.path.isdir(os.path.join(VAL_DIR, d))]
        if len(subdirs) >= 200:
            print("✅ 验证集似乎已经格式化好了，可以直接运行测试代码。")
            return
        else:
            print("❌ 错误：找不到 'images' 文件夹，也没有分好的类别文件夹。请检查路径。")
            return

    print("开始格式化验证集，这可能需要几秒钟...")

    # 2. 读取标注文件
    val_img_dict = {}
    with open(ANNOTATION_FILE, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            val_img_dict[parts[0]] = parts[1]

    # 3. 移动图片
    count = 0
    for img_filename, class_id in val_img_dict.items():
        # 源文件路径
        src_path = os.path.join(IMAGES_DIR, img_filename)
        
        # 目标文件夹路径 (e.g., val/n02124075)
        class_dir = os.path.join(VAL_DIR, class_id)
        os.makedirs(class_dir, exist_ok=True)
        
        # 目标文件路径
        dst_path = os.path.join(class_dir, img_filename)
        
        # 移动
        if os.path.exists(src_path):
            os.rename(src_path, dst_path)
            count += 1
            
    # 4. 清理空的 images 文件夹
    try:
        os.rmdir(IMAGES_DIR)
    except:
        pass
        
    print(f"🎉 成功移动了 {count} 张图片到 200 个类别文件夹中！")

if __name__ == "__main__":
    format_val()