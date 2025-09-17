import os
import json
import numpy as np
from scene.colmap_loader import read_extrinsics_binary, read_points3D_binary_
from scene_partition import points_in_rotated_rectangle, expand_rectangle
from utils.general_utils import storePly
import argparse
from utils.utils import parse_cfg


def fetch_local_pcd(scene_dirpath, block_pcd_filepath, views_id, scene_scale=1.0, bbx_expand=None, vertical_axis="y"):
    """
    Fetch point cloud for a block, including points from views and within the expanded bounding box.

    Args:
        scene_dirpath (str): Path to COLMAP scene data.
        block_pcd_filepath (str): Path to save the point cloud PLY file.
        views_id (list): List of view IDs to fetch points from.
        scene_scale (float): Scaling factor for point cloud coordinates.
        bbx_expand (np.ndarray): Expanded 3D bounding box [8, 3].
        vertical_axis (str): Vertical axis for projection ("x", "y", or "z").

    Returns:
        int: Number of points in the point cloud.
    """
    assert os.path.exists(os.path.join(scene_dirpath, "sparse/0")), "sparse folder does not exist."
    cameras_extrinsic_file = os.path.join(scene_dirpath, "sparse/0", "images.bin")
    cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)

    points3D = read_points3D_binary_(os.path.join(scene_dirpath, "sparse/0/points3D.bin"), scene_scale)
    points3D_ids = list(points3D.keys())
    points3D_xyz = np.array([points3D[pt_id].xyz for pt_id in points3D_ids])

    # Fetch points from views
    points3D_ids_total = set()
    for view_id in views_id:
        if view_id not in cam_extrinsics:
            print(f"View {view_id} not found in updated COLMAP data, skipping.")
            continue
        extr = cam_extrinsics[view_id]
        points3D_ids_view = extr.point3D_ids[extr.point3D_ids != -1]
        points3D_ids_total.update(points3D_ids_view)

    # Include points within bbx_expand
    if bbx_expand is not None:
        vertical_axis_idx = {"x": 0, "y": 1, "z": 2}[vertical_axis]
        if vertical_axis == "y":
            pts_2d = points3D_xyz[:, [0, 2]]  # x, z
            rect_2d = bbx_expand[:4, [0, 2]]
            vertical_min, vertical_max = bbx_expand[:, 1].min(), bbx_expand[:, 1].max()
        elif vertical_axis == "z":
            pts_2d = points3D_xyz[:, [0, 1]]  # x, y
            rect_2d = bbx_expand[:4, [0, 1]]
            vertical_min, vertical_max = bbx_expand[:, 2].min(), bbx_expand[:, 2].max()
        elif vertical_axis == "x":
            pts_2d = points3D_xyz[:, [1, 2]]  # y, z
            rect_2d = bbx_expand[:4, [1, 2]]
            vertical_min, vertical_max = bbx_expand[:, 0].min(), bbx_expand[:, 0].max()
        else:
            raise ValueError("vertical_axis should be x/y/z")

        # Expand rectangle and vertical bounds
        rect_2d_expanded = expand_rectangle(rect_2d, ratio=0.05)  # Match config expand_ratio
        mask_2d = points_in_rotated_rectangle(pts_2d, rect_2d_expanded)
        mask_vertical = (points3D_xyz[:, vertical_axis_idx] >= vertical_min * 0.95) & \
                        (points3D_xyz[:, vertical_axis_idx] <= vertical_max * 1.05)
        mask = mask_2d & mask_vertical
        points3D_ids_total.update(np.array(points3D_ids)[mask])

    points3D_ids_total = list(points3D_ids_total)
    num_pts = len(points3D_ids_total)
    if num_pts == 0:
        print("No points found for the block.")
        return num_pts

    xyzs = np.array([points3D[pt_id].xyz for pt_id in points3D_ids_total])
    rgbs = np.array([points3D[pt_id].rgb for pt_id in points3D_ids_total])
    os.makedirs(os.path.dirname(block_pcd_filepath), exist_ok=True)
    storePly(block_pcd_filepath, xyzs, rgbs)
    return num_pts


def update_block_pcd_and_views(cfg, block_id, updated_scene_dirpath):
    """
    Update the point cloud and views for a specific block, retaining all original views and adding new ones.

    Args:
        cfg: Configuration object with scene_dirpath, output_dirpath, scene_scale, etc.
        block_id (int): ID of the block to update.
        updated_scene_dirpath (str): Path to updated COLMAP data (with new images and points).
    """
    # Step 1: Load original blocks_info
    blocks_info_jsonpath = os.path.join(cfg.output_dirpath, "blocks_info.json")
    with open(blocks_info_jsonpath, "r") as json_file:
        blocks_info = json.load(json_file)

    if str(block_id) not in blocks_info:
        raise ValueError(f"Block ID {block_id} not found in blocks_info.json")

    block_info = blocks_info[str(block_id)]
    bbx_expand = np.array(block_info["bbx_expand"])  # [8, 3]
    original_views = set(block_info["views_id"])  # Retain all original views
    vertical_axis = cfg.vertical_axis
    vertical_axis_idx = {"x": 0, "y": 1, "z": 2}[vertical_axis]

    # Step 2: Load updated COLMAP data
    cameras_extrinsic_file = os.path.join(updated_scene_dirpath, "sparse/0", "images.bin")
    cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)

    points3D_bin_path = os.path.join(updated_scene_dirpath, "sparse/0/points3D.bin")
    points3D = read_points3D_binary_(points3D_bin_path, scale=cfg.scene_scale)
    points3D_ids = np.array(list(points3D.keys()))
    points3D_xyz = np.stack([pt.xyz for pt in points3D.values()], axis=0)

    # Step 3: Filter points within the block's expanded bounding box
    if vertical_axis == "y":
        pts_2d = points3D_xyz[:, [0, 2]]  # x, z
        rect_2d = bbx_expand[:4, [0, 2]]
        vertical_min, vertical_max = bbx_expand[:, 1].min(), bbx_expand[:, 1].max()
    elif vertical_axis == "z":
        pts_2d = points3D_xyz[:, [0, 1]]  # x, y
        rect_2d = bbx_expand[:4, [0, 1]]
        vertical_min, vertical_max = bbx_expand[:, 2].min(), bbx_expand[:, 2].max()
    elif vertical_axis == "x":
        pts_2d = points3D_xyz[:, [1, 2]]  # y, z
        rect_2d = bbx_expand[:4, [1, 2]]
        vertical_min, vertical_max = bbx_expand[:, 0].min(), bbx_expand[:, 0].max()
    else:
        raise ValueError("vertical_axis should be x/y/z")

    rect_2d_expanded = expand_rectangle(rect_2d, ratio=cfg.expand_ratio)  # Use config expand_ratio: 0.05
    mask_2d = points_in_rotated_rectangle(pts_2d, rect_2d_expanded)
    mask_vertical = (points3D_xyz[:, vertical_axis_idx] >= vertical_min * 0.95) & \
                    (points3D_xyz[:, vertical_axis_idx] <= vertical_max * 1.05)
    mask = mask_2d & mask_vertical

    block_points_ids = points3D_ids[mask]
    if len(block_points_ids) < 1000:  # Relaxed threshold
        print(f"Warning: Only {len(block_points_ids)} points in block {block_id}. Consider increasing expand_ratio.")
        return

    # Debug: Compare point cloud ranges
    print(f"Original bbx_expand range: {bbx_expand.min(axis=0)}, {bbx_expand.max(axis=0)}")
    print(f"Updated points3D_xyz range: {points3D_xyz.min(axis=0)}, {points3D_xyz.max(axis=0)}")

    # Step 4: Assign views (retain original + add new)
    block_related_image_ids = set()
    for pt_id in block_points_ids:
        block_related_image_ids.update(list(map(int, points3D[pt_id].image_ids)))

    # Merge with original views
    block_related_image_ids = block_related_image_ids | original_views

    block_image_ids = []
    for image_id in block_related_image_ids:
        if image_id not in cam_extrinsics:
            print(f"View {image_id} not in updated COLMAP data, excluding.")
            continue
        view_points = set(cam_extrinsics[image_id].point3D_ids)
        block_points_set = set(block_points_ids)
        cover_ratio_view = len(view_points & block_points_set) / len(view_points) if len(view_points) > 0 else 0
        cover_ratio_block = len(view_points & block_points_set) / len(block_points_set) if len(
            block_points_set) > 0 else 0

        # Retain original views; add new views with relaxed thresholds
        if image_id in original_views or cover_ratio_view > cfg.cover_ratio_thresh or cover_ratio_block > 0.1:
            block_image_ids.append(image_id)
            status = "retained" if image_id in original_views else "added"
            print(
                f"View {image_id} {status}: cover_ratio_view={cover_ratio_view:.3f}, cover_ratio_block={cover_ratio_block:.3f}")
        else:
            print(
                f"View {image_id} excluded: cover_ratio_view={cover_ratio_view:.3f}, cover_ratio_block={cover_ratio_block:.3f}")

    if len(block_image_ids) < 10:  # Relaxed threshold
        print(f"Warning: Only {len(block_image_ids)} views for block {block_id}. Block not updated.")
        return

    # Step 5: Save updated point cloud
    block_pcd_filepath = os.path.join(cfg.output_dirpath, f"block_init_pcd/block_{block_id:03d}_init_pcd_updated.ply")
    num_pts = fetch_local_pcd(updated_scene_dirpath, block_pcd_filepath, block_image_ids, cfg.scene_scale, bbx_expand,
                              vertical_axis)

    print(f"Updated block {block_id}: {num_pts} points, {len(block_image_ids)} views")

    # Step 6: Update blocks_info
    block_info["views_id"] = block_image_ids
    block_info["num_views"] = len(block_image_ids)
    block_info["num_pts"] = num_pts
    block_info["block_pcd_filepath"] = block_pcd_filepath

    blocks_info[str(block_id)] = block_info

    # Save updated blocks_info
    with open(blocks_info_jsonpath, "w") as json_file:
        json.dump(blocks_info, json_file, indent=4)

    print(f"Block {block_id} updated successfully. blocks_info.json saved.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Update a specific block's point cloud and views.")
    parser.add_argument("--config", "-c", type=str, default="./configs/rubble.yaml", help="config filepath")
    parser.add_argument("--block_id", "-b", type=int, required=True, help="ID of the block to update")
    parser.add_argument("--updated_scene_dirpath", "-u", type=str, required=True, help="Path to updated COLMAP data")
    args = parser.parse_args()

    cfg = parse_cfg(args)
    update_block_pcd_and_views(cfg, args.block_id, args.updated_scene_dirpath)

#python update_block.py --config configs/2.yaml --block_id 3 --updated_scene_dirpath data\3