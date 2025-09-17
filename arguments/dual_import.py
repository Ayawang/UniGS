# dual_import_safe.py
import sys
import os
import importlib.util
import types

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def load_package_from_path(alias, path):
    """
    动态加载一个 Python 包到指定别名 `alias`
    path: 包的目录路径，必须包含 __init__.py
    返回: 加载后的顶层模块
    """
    # 创建一个空模块对象
    module = types.ModuleType(alias)
    module.__path__ = [path]  # 指定包搜索路径
    module.__file__ = os.path.join(path, "__init__.py")

    # 将模块注册到 sys.modules，避免内部相对 import 冲突
    sys.modules[alias] = module

    # 加载 __init__.py
    init_file = os.path.join(path, "__init__.py")
    spec = importlib.util.spec_from_file_location(alias, init_file)
    loader = spec.loader
    loader.exec_module(module)

    return module


# ----------- vastGaussian 版本 -----------
radegs_path = os.path.join(PROJECT_ROOT, "submodules", "radegs", "diff-gaussian-rasterization",  "diff_gaussian_rasterization")
radegs_module = load_package_from_path("rade_raster", radegs_path)
RadeGSSettings = radegs_module.GaussianRasterizationSettings
RadeGSRasterizer = radegs_module.GaussianRasterizer

# ----------- cityGaussian 版本 -----------
city_path = os.path.join(PROJECT_ROOT, "submodules", "citygs", "diff-gaussian-rasterization",  "diff_gaussian_rasterization")
city_module = load_package_from_path("city_raster", city_path)
CitySettings = city_module.GaussianRasterizationSettings
CityRasterizer = city_module.GaussianRasterizer
