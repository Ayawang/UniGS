import os
import shutil
import re

# 设置源目录和目标目录
source_dir = './data/data_0515/images'  # 替换为你的源目录路径
target_dir = './data/data_0515/images1'  # 替换为你的目标目录路径

# 确保目标目录存在
os.makedirs(target_dir, exist_ok=True)

# 正则表达式匹配3位数字的jpg文件名，例如 "001.jpg"
pattern = re.compile(r'^\d{3}\.jpg$', re.IGNORECASE)

# 遍历源目录中的文件
for filename in os.listdir(source_dir):
    if pattern.match(filename):
        # 构建完整的源文件和目标文件路径
        src_file = os.path.join(source_dir, filename)
        dst_file = os.path.join(target_dir, filename)

        # 复制文件
        shutil.copy2(src_file, dst_file)
        print(f"已复制: {filename}")

print("复制完成。")