import os
import argparse
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def rename_jpg_files(input_dir):
    """
    重命名指定目录中的 JPG 文件，去掉下划线及其后面的内容，仅保留下划线前的部分。
    例如：0001_0.jpg -> 0001.jpg
    """
    # 检查输入目录是否存在
    if not os.path.isdir(input_dir):
        logger.error(f"输入目录不存在：{input_dir}")
        raise ValueError(f"输入目录不存在：{input_dir}")

    # 获取目录中的所有文件
    files = os.listdir(input_dir)
    jpg_files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg'))]

    if not jpg_files:
        logger.warning(f"在目录 {input_dir} 中未找到任何 JPG 文件")
        return

    # 统计重命名操作
    renamed_count = 0
    skipped_count = 0

    for jpg_file in jpg_files:
        # 分离文件名和扩展名
        base_name, ext = os.path.splitext(jpg_file)

        # 提取下划线前的部分
        if '_' not in base_name:
            logger.info(f"文件名 {jpg_file} 不包含下划线，跳过")
            skipped_count += 1
            continue

        new_base_name = base_name.split('_')[0]
        new_file_name = new_base_name + ext
        old_file_path = os.path.join(input_dir, jpg_file)
        new_file_path = os.path.join(input_dir, new_file_name)

        # 检查目标文件名是否已存在
        if os.path.exists(new_file_path) and new_file_path != old_file_path:
            logger.warning(f"目标文件名 {new_file_name} 已存在，跳过 {jpg_file}")
            skipped_count += 1
            continue

        # 执行重命名
        try:
            os.rename(old_file_path, new_file_path)
            logger.info(f"已重命名：{jpg_file} -> {new_file_name}")
            renamed_count += 1
        except Exception as e:
            logger.error(f"重命名 {jpg_file} 失败：{str(e)}")
            skipped_count += 1

    # 总结
    logger.info(f"重命名完成：成功 {renamed_count} 个文件，跳过 {skipped_count} 个文件")


if __name__ == '__main__':
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="Rename JPG files by keeping only the part before the underscore.")
    parser.add_argument('--input_dir', type=str, default='.',
                        help='Directory containing JPG files (default: current directory)')

    args = parser.parse_args()

    # 调用重命名函数
    rename_jpg_files(args.input_dir)