import zipfile
import os

# 配置
ZIP_FILE = "jpeg-512x512.zip"
EXTRACT_PATH = "./flowers_data"

def unzip_and_inspect():
    print(f"正在解压 {ZIP_FILE} 到 {EXTRACT_PATH} ...")
    
    if not os.path.exists(EXTRACT_PATH):
        with zipfile.ZipFile(ZIP_FILE, 'r') as zip_ref:
            zip_ref.extractall(EXTRACT_PATH)
        print("✅ 解压完成！")
    else:
        print("⚠️ 文件夹已存在，跳过解压。")

    # 检查结构
    print("\n--- 文件夹结构检查 ---")
    for subset in ['train', 'val', 'test']:
        subset_path = os.path.join(EXTRACT_PATH, subset)
        if os.path.exists(subset_path):
            items = os.listdir(subset_path)
            # 检查是文件夹（有子类）还是图片（扁平结构）
            is_folder = os.path.isdir(os.path.join(subset_path, items[0])) if items else False
            count = len(items)
            print(f"[{subset}] 目录: 包含 {count} 个{'子文件夹 (类别)' if is_folder else '文件 (图片)'}")
        else:
            print(f"❌ 警告: 找不到 {subset} 目录")

if __name__ == "__main__":
    unzip_and_inspect()