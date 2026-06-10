import os
import random
import shutil

# ===================== 参数配置 =====================
random.seed(42)
data_dir = r"C:\Users\GIV\Data\拼接数据\823-100\selectimg"        # 原始图像路径
mask_dir = r"C:\Users\GIV\Data\拼接数据\823-100\mask15"         # 掩膜路径（与图像一一对应）
save_dir = r"C:\Users\GIV\Data\拼接数据\823-100\split_dataset\dataset15"      # 划分后保存目录

train_ratio = 0.8
val_ratio = 0.1
test_ratio = 0.1

# ===================== 准备列表 =====================
# 获取所有文件名（假设扩展名为 .tif，可根据需要修改）
images = [f for f in os.listdir(data_dir) if f.endswith(".tif")]
images.sort()
random.shuffle(images)

n = len(images)
n_train = int(train_ratio * n)
n_val = int(val_ratio * n)

train_files = images[:n_train]
val_files = images[n_train:n_train + n_val]
test_files = images[n_train + n_val:]

print(f"Train: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}")

# ===================== 创建保存目录 =====================
for split in ['train', 'val', 'test']:
    os.makedirs(os.path.join(save_dir, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(save_dir, split, "masks"), exist_ok=True)

# ===================== 复制文件 =====================
def copy_files(file_list, split):
    for f in file_list:
        src_img = os.path.join(data_dir, f)
        src_mask = os.path.join(mask_dir, f.replace(".tif", ".png"))  # 如果掩膜为 png，可修改
        dst_img = os.path.join(save_dir, split, "images", f)
        dst_mask = os.path.join(save_dir, split, "masks", os.path.basename(src_mask))
        if os.path.exists(src_img) and os.path.exists(src_mask):
            shutil.copy(src_img, dst_img)
            shutil.copy(src_mask, dst_mask)

copy_files(train_files, 'train')
copy_files(val_files, 'val')
copy_files(test_files, 'test')

print("✅ 数据划分完成！文件已复制到：", save_dir)
