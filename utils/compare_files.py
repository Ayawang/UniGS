import os
import shutil

def compare_and_manage_files(path_a, path_b, target_path, ext_a='.jpg', ext_b='.npy'):
    """
    对比两个路径下的文件，删除路径B中多余的npy文件，并将路径A中独有的jpg文件复制到目标文件夹
    path_a: 第一个路径（例如包含.jpg文件的路径）
    path_b: 第二个路径（例如包含.npy文件的路径）
    target_path: 目标路径，用于存放路径A中独有的jpg文件
    ext_a: 第一个路径文件的扩展名（默认为.jpg）
    ext_b: 第二个路径文件的扩展名（默认为.npy）
    """
    # 确保目标文件夹存在
    if not os.path.exists(target_path):
        os.makedirs(target_path)

    # 获取路径下所有文件的文件名（不包括扩展名）
    files_a = {os.path.splitext(f)[0] for f in os.listdir(path_a) if f.endswith(ext_a)}
    files_b = {os.path.splitext(f)[0] for f in os.listdir(path_b) if f.endswith(ext_b)}

    # 找到匹配和不匹配的文件
    matched = files_a.intersection(files_b)
    missing_in_b = files_a - files_b  # 路径A中有但路径B中没有的文件
    missing_in_a = files_b - files_a  # 路径B中有但路径A中没有的文件

    # 删除路径B中多余的npy文件
    # for fname in missing_in_a:
    #     npy_file = os.path.join(path_b, f"{fname}{ext_b}")
    #     try:
    #         os.remove(npy_file)
    #         print(f"已删除: {npy_file}")
    #     except FileNotFoundError:
    #         print(f"文件未找到，无法删除: {npy_file}")
    #     except Exception as e:
    #         print(f"删除文件 {npy_file} 时出错: {e}")

    # 复制路径A中独有的jpg文件到目标文件夹
    for fname in missing_in_b:
        jpg_file = os.path.join(path_a, f"{fname}{ext_a}")
        target_file = os.path.join(target_path, f"{fname}{ext_a}")
        try:
            shutil.copy2(jpg_file, target_file)
            print(f"已复制: {jpg_file} -> {target_file}")
        except FileNotFoundError:
            print(f"文件未找到，无法复制: {jpg_file}")
        except Exception as e:
            print(f"复制文件 {jpg_file} 时出错: {e}")

    # 输出结果
    print(f"\n总共检查了 {len(files_a)} 个 {ext_a} 文件和 {len(files_b)} 个 {ext_b} 文件")
    print("\n匹配的文件:")
    for fname in sorted(matched):
        print(f"{fname}{ext_a} <-> {fname}{ext_b}")

    print("\n已复制到目标文件夹的文件:")
    for fname in sorted(missing_in_b):
        print(f"{fname}{ext_a}")

    print("\n已删除的路径B中的文件:")
    for fname in sorted(missing_in_a):
        print(f"{fname}{ext_b}")

# 示例用法
if __name__ == "__main__":
    path_a = "/home/aya/Files/BlockGaussian+radegs/data/data0630/images"  # 替换为实际路径A
    path_b = "/home/aya/Files/BlockGaussian+radegs/data/data0630/normal/vis"  # 替换为实际路径B
    target_path = "/home/aya/Files/BlockGaussian+radegs/data/data0630/images11"  # 替换为目标文件夹路径
    compare_and_manage_files(path_a, path_b, target_path)