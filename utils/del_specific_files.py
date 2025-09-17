import os


def delete_padded_files(folder_path, ranges, extension="npy", pad_width=4):
    """
    删除指定文件夹中编号在指定范围内的文件，文件名补全为指定位数的数字。

    参数：
        folder_path: 文件夹路径
        ranges: 包含编号范围的列表，每个范围是一个(start_num, end_num)的元组
        extension: 文件扩展名（默认为npy）
        pad_width: 数字补全的位数（默认为4，例如0030）
    """
    for start_num, end_num in ranges:
        for i in range(start_num, end_num + 1):
            # 使用zfill补全数字到指定位数
            file_name = f"{prefix}{str(i).zfill(pad_width)}.{extension}"
            # file_name = f"{str(i).zfill(pad_width)}.{extension}"
            file_path = os.path.join(folder_path, file_name)
            try:
                if os.path.exists(file_path):
                    os.remove(file_path)
                    print(f"已删除: {file_name}")
                else:
                    print(f"文件不存在: {file_name}")
            except Exception as e:
                print(f"删除 {file_name} 时出错: {e}")


# 示例用法
folder_path = "/home/aya/Files/BlockGaussian+radegs/data/5_all_colmap/normal/vis"  # 替换为实际路径
ranges = [(2872, 2908), (2961, 2993),(3043,3077)]  # 指定的编号范围：0030.npy-0060.npy 和 0144.npy-0177.npy ranges = [(30, 60), (144, 177)]
extension = "npy"
prefix = "p4"
pad_width = 4  # 补全到4位数字

delete_padded_files(folder_path, ranges, extension, pad_width)