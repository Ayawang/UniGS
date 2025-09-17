import os
import numpy as np
from plyfile import PlyData, PlyElement


def mkdir_p(path):
    """创建目录（如果不存在）"""
    if path and not os.path.exists(path):
        os.makedirs(path)


def construct_list_of_attributes():
    """构造属性列表，排除 filter_3D"""
    attributes = [
        'x', 'y', 'z',
        'nx', 'ny', 'nz',
        'f_dc_0', 'f_dc_1', 'f_dc_2'
    ]
    attributes += [f'f_rest_{i}' for i in range(45)]
    attributes += ['opacity']
    attributes += ['scale_0', 'scale_1', 'scale_2']
    attributes += ['rot_0', 'rot_1', 'rot_2', 'rot_3']
    return attributes


def read_and_remove_filter_3d(input_path, output_path):
    """读取 PLY 文件，移除 filter_3D 属性，并保存新文件"""
    # 读取 PLY 文件
    plydata = PlyData.read(input_path)

    # 获取顶点数据
    vertex_data = plydata['vertex']

    # 构造属性列表（排除 filter_3D）
    attributes = construct_list_of_attributes()
    dtype_full = [(attribute, 'f4') for attribute in attributes]

    # 提取所有属性（排除 filter_3D）
    num_vertices = len(vertex_data)
    data = np.empty(num_vertices, dtype=dtype_full)

    for i, attr in enumerate(attributes):
        data[attr] = vertex_data[attr]

    # 创建新的 PlyElement
    elements = np.array([tuple(row) for row in data], dtype=dtype_full)
    el = PlyElement.describe(elements, 'vertex')

    # 创建输出目录
    mkdir_p(os.path.dirname(output_path))

    # 保存新的 PLY 文件
    PlyData([el], byte_order='<').write(output_path)
    print(f"已保存新 PLY 文件（移除 filter_3D）：{output_path}")


# 使用示例
if __name__ == "__main__":
    input_file = "/home/aya/Files/BlockGaussian+radegs/output/budaoweng/point_cloud/0/1.ply"  # 替换为你的输入 PLY 文件路径
    output_file = "output.ply"  # 替换为输出 PLY 文件路径
    read_and_remove_filter_3d(input_file, output_file)