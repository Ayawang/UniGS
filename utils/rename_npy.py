import os

# 指定目录（当前目录）
directory = "./data/5/normal/vis"

# 遍历目录中的 .npy 文件
for filename in os.listdir(directory):
    if filename.endswith(".npy"):
        try:
            # 提取文件名中的数字部分（去掉 .npy 后缀）
            number = int(filename.replace(".npy", ""))
            # 生成新文件名，格式为 (number+1) 四位数字 + "_" + number + ".npy"
            new_filename = f"{number + 1:04d}_{number}.npy"
            # 重命名文件
            os.rename(
                os.path.join(directory, filename),
                os.path.join(directory, new_filename)
            )
            print(f"Renamed {filename} to {new_filename}")
        except ValueError:
            print(f"Skipping {filename}: not a valid number")