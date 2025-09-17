import os
import yaml
import easydict
import argparse
from scene.gaussian_model import GaussianModel
from utils.utils import load_gs_ply
from plyfile import PlyData, PlyElement
import numpy as np


def save_gs_ply(plypath, xyz, features_dc, features_rest, opacity, scaling, rotation):
    os.makedirs(os.path.dirname(plypath), exist_ok=True)

    normals = np.zeros_like(xyz)
    f_dc = features_dc.reshape(features_dc.shape[0], -1)
    f_rest = features_rest.reshape(features_rest.shape[0], -1)

    l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
    for i in range(f_dc.shape[1]):
        l.append('f_dc_{}'.format(i))
    for i in range(f_rest.shape[1]):
        l.append('f_rest_{}'.format(i))
    l.append('opacity')
    for i in range(scaling.shape[1]):
        l.append('scale_{}'.format(i))
    for i in range(rotation.shape[1]):
        l.append('rot_{}'.format(i))
    dtype_full = [(attribute, 'f4') for attribute in l]

    elements = np.empty(xyz.shape[0], dtype=dtype_full)
    attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacity, scaling, rotation), axis=1)
    elements[:] = list(map(tuple, attributes))
    el = PlyElement.describe(elements, 'vertex')
    PlyData([el]).write(plypath)


def merge_blocks(sh_degree, ply_filepaths, merged_plypath):
    xyz_all, features_dc_all, features_extra_all, opacities_all, scales_all, rots_all = [], [], [], [], [], []
    for ply_filepath in ply_filepaths:
        xyz, features_dc, features_extra, opacities, scales, rots = load_gs_ply(sh_degree, ply_filepath)
        xyz_all.append(xyz)
        features_dc_all.append(features_dc)
        features_extra_all.append(features_extra)
        opacities_all.append(opacities)
        scales_all.append(scales)
        rots_all.append(rots)

    xyz_all = np.concatenate(xyz_all, axis=0)
    features_dc_all = np.concatenate(features_dc_all, axis=0)
    features_extra_all = np.concatenate(features_extra_all, axis=0)
    opacities_all = np.concatenate(opacities_all, axis=0)
    scales_all = np.concatenate(scales_all, axis=0)
    rots_all = np.concatenate(rots_all, axis=0)

    print("Num points of merged scene pcd:", xyz_all.shape[0])
    save_gs_ply(merged_plypath, xyz_all, features_dc_all, features_extra_all, opacities_all, scales_all, rots_all)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Merge existing point clouds from point_cloud_postfix directory.")
    parser.add_argument("--optimized_path", "-o", type=str, default="./output/rubble", help="optimized scene dirpath")
    args = parser.parse_args()

    # Load configuration
    config_filepath = os.path.join(args.optimized_path, "config.yaml")
    with open(config_filepath, "rb") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    cfg = easydict.EasyDict(cfg)
    cfg.output_dirpath = args.optimized_path

    # Get sh_degree from config
    sh_degree = cfg.sh_degree

    # Define output path for merged point cloud
    merged_plypath = os.path.join(cfg.output_dirpath, "point_cloud_merged.ply")

    # Collect all .ply files from point_cloud_postfix, excluding specific block IDs
    excluded_blocks = [11, 12, 13, 14, 15, 20,22,25, 31]
    ply_filepaths = []
    postfix_dir = os.path.join(cfg.output_dirpath, "point_cloud_postfix")

    for block_id in range(1000):  # Assuming a reasonable upper limit for block IDs
        if block_id in excluded_blocks:
            continue
        ply_filepath = os.path.join(postfix_dir, f"point_cloud_{block_id}.ply")
        if os.path.exists(ply_filepath):
            ply_filepaths.append(ply_filepath)
        else:
            break  # Stop if no more files are found (assuming sequential block IDs)

    if not ply_filepaths:
        print("No point cloud files found in", postfix_dir)
    else:
        print(f"Found {len(ply_filepaths)} point cloud files to merge.")
        merge_blocks(sh_degree, ply_filepaths, merged_plypath)
        print(f"Merged point cloud saved to {merged_plypath}")