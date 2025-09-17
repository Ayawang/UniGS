import os
import json
import numpy as np
import open3d as o3d
from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt
from scene.colmap_loader import read_extrinsics_binary, read_points3D_binary_, qvec2rotmat
from utils.utils import read_pcdfile
from utils.general_utils import storePly


def minimum_area_bounding_rectangle(polygon: np.ndarray) -> np.ndarray:
    """
    Compute the minimum area bounding rectangle for a given polygon.
    Parameters:
        polygon (np.ndarray): An array of shape [N, 2] representing the polygon's vertices.
    Returns:
        np.ndarray: An array of shape [4, 2] representing the vertices of the minimum area bounding rectangle.
    """
    polygon = np.asarray(polygon)
    hull = ConvexHull(polygon)
    hull_points = polygon[hull.vertices]
    min_area = float('inf')
    best_rectangle = None
    for i in range(len(hull_points)):
        p1 = hull_points[i]
        p2 = hull_points[(i + 1) % len(hull_points)]
        edge = p2 - p1
        angle = np.arctan2(edge[1], edge[0])
        cos_theta = np.cos(-angle)
        sin_theta = np.sin(-angle)
        rotation_matrix = np.array([[cos_theta, -sin_theta], [sin_theta, cos_theta]])
        rotated_points = np.dot(hull_points, rotation_matrix.T)
        min_x, min_y = np.min(rotated_points, axis=0)
        max_x, max_y = np.max(rotated_points, axis=0)
        area = (max_x - min_x) * (max_y - min_y)
        if area < min_area:
            min_area = area
            best_rectangle = np.array([
                [min_x, min_y],
                [max_x, min_y],
                [max_x, max_y],
                [min_x, max_y]
            ])
            best_rectangle = np.dot(best_rectangle, rotation_matrix)
    return best_rectangle


def expand_rectangle(rect_vertices, ratio):
    """
    Expand a rectangle by a given ratio around its center.
    Parameters:
        rect_vertices (np.ndarray): Rectangle vertices [4, 2].
        ratio (float): Expansion ratio.
    Returns:
        np.ndarray: Expanded rectangle vertices [4, 2].
    """
    center = np.mean(rect_vertices, axis=0)
    rect_expand_vertices = center + (rect_vertices - center) * (1 + ratio)
    return rect_expand_vertices


def plot_rectangle(rectangle: np.ndarray, color=np.random.rand(3), text=None):
    """
    Plot a rectangle given its vertices and fill it with color.
    Parameters:
        rectangle (np.ndarray): An array of shape [4, 2] representing the rectangle's vertices.
        color (np.ndarray): The fill color of the rectangle.
        text (str, optional): Text to display at the center of the rectangle.
    """
    rectangle_closed = np.vstack([rectangle, rectangle[0]])
    plt.fill(rectangle_closed[:, 0], rectangle_closed[:, 1], color=color, alpha=0.3)
    plt.plot(rectangle_closed[:, 0], rectangle_closed[:, 1], color=color, alpha=0.3)
    if text is not None:
        center_x = (rectangle[0][0] + rectangle[2][0]) / 2
        center_y = (rectangle[0][1] + rectangle[2][1]) / 2
        font_size = int(abs(rectangle[0][0] - rectangle[2][0]) / 10)
        plt.text(center_x, center_y, text, fontsize=font_size, color='blue')


def fetch_local_pcd(scene_dirpath, block_pcd_filepath, views_id, scene_scale=1.0):
    """
    Fetch point cloud data for specified views and save to a PLY file.
    Parameters:
        scene_dirpath (str): Path to the scene directory.
        block_pcd_filepath (str): Path to save the point cloud PLY file.
        views_id (list): List of view IDs to fetch points for.
        scene_scale (float): Scaling factor for the scene.
    Returns:
        int: Number of points in the point cloud.
    """
    assert os.path.exists(os.path.join(scene_dirpath, "sparse/0")), "Sparse folder does not exist."
    try:
        cameras_extrinsic_file = os.path.join(scene_dirpath, "sparse/0", "images.bin")
        cam_extrinsics = read_extrinsics_binary(cameras_extrinsic_file)
    except:
        raise FileNotFoundError("Could not read images.bin.")

    bin_path = os.path.join(scene_dirpath, "sparse/0/points3D.bin")
    points3D = read_points3D_binary_(bin_path, scene_scale)

    points3D_ids_total = set()
    for view_id in views_id:
        extr = cam_extrinsics[view_id]
        points3D_ids = extr.point3D_ids[extr.point3D_ids != -1]
        points3D_ids_total.update(points3D_ids)

    points3D_ids_total = list(points3D_ids_total)
    num_pts = len(points3D_ids_total)
    if num_pts == 0:
        return 0

    xyzs = np.array([points3D[pt_id].xyz for pt_id in points3D_ids_total])
    rgbs = np.array([points3D[pt_id].rgb for pt_id in points3D_ids_total])
    os.makedirs(os.path.dirname(block_pcd_filepath), exist_ok=True)
    storePly(block_pcd_filepath, xyzs, rgbs)
    return num_pts


def merge_blocks(cfg, block_idx_1, block_idx_2, vertical_axis="z"):
    """
    Merge two blocks specified by their indices and update the blocks_info.json file.
    Parameters:
        cfg: Configuration object containing scene_dirpath, output_dirpath, scene_scale, expand_ratio, etc.
        block_idx_1 (int): Index of the first block to merge.
        block_idx_2 (int): Index of the second block to merge.
        vertical_axis (str): The vertical axis ('x', 'y', or 'z') for 2D projection.
    """
    vertical_axis_idx = {"x": 0, "y": 1, "z": 2}[vertical_axis]

    # Load blocks_info.json
    blocks_info_jsonpath = os.path.join(cfg.output_dirpath, "blocks_info.json")
    if not os.path.exists(blocks_info_jsonpath):
        raise FileNotFoundError(f"blocks_info.json not found at {blocks_info_jsonpath}")

    with open(blocks_info_jsonpath, "r") as json_file:
        blocks_info = json.load(json_file)

    # Validate block indices
    if str(block_idx_1) not in blocks_info or str(block_idx_2) not in blocks_info:
        raise ValueError(f"Block indices {block_idx_1} or {block_idx_2} not found in blocks_info.")

    # Get block information
    block_1 = blocks_info[str(block_idx_1)]
    block_2 = blocks_info[str(block_idx_2)]

    # Extract 2D vertices based on vertical axis
    if vertical_axis == "z":
        rect_1 = np.array(block_1["bbx"])[:4, :2]
        rect_2 = np.array(block_2["bbx"])[:4, :2]
    elif vertical_axis == "y":
        rect_1 = np.array(block_1["bbx"])[:4, [0, 2]]
        rect_2 = np.array(block_2["bbx"])[:4, [0, 2]]
    else:  # x
        rect_1 = np.array(block_1["bbx"])[:4, [1, 2]]
        rect_2 = np.array(block_2["bbx"])[:4, [1, 2]]

    # Combine vertices and compute new bounding rectangle
    combined_points = np.vstack((rect_1, rect_2))
    merged_rect = minimum_area_bounding_rectangle(combined_points)

    # Expand the merged rectangle
    rect_expand = expand_rectangle(merged_rect, ratio=cfg.expand_ratio)

    # Compute 3D bounding box
    pcd_1 = read_pcdfile(block_1["block_pcd_filepath"])
    pcd_2 = read_pcdfile(block_2["block_pcd_filepath"])
    points_1 = np.asarray(pcd_1.points)
    points_2 = np.asarray(pcd_2.points)
    combined_points_3d = np.vstack((points_1, points_2))

    vertical_axis_min = np.percentile(combined_points_3d[:, vertical_axis_idx], 1)
    vertical_axis_max = np.percentile(combined_points_3d[:, vertical_axis_idx], 99)
    vertical_axis_max += (vertical_axis_max - vertical_axis_min) * 0.2
    vertical_axis_min -= (vertical_axis_max - vertical_axis_min) * 0.2

    bbx = np.zeros((8, 3))
    bbx[:4, :2], bbx[:4, 2] = merged_rect, np.array([vertical_axis_min] * 4)
    bbx[4:, :2], bbx[4:, 2] = merged_rect, np.array([vertical_axis_max] * 4)
    bbx_expand = np.zeros((8, 3))
    bbx_expand[:4, :2], bbx_expand[:4, 2] = rect_expand, np.array([vertical_axis_min] * 4)
    bbx_expand[4:, :2], bbx_expand[4:, 2] = rect_expand, np.array([vertical_axis_max] * 4)

    if vertical_axis == "x":
        bbx[:, [0, 1, 2]] = bbx[:, [2, 0, 1]]
        bbx_expand[:, [0, 1, 2]] = bbx_expand[:, [2, 0, 1]]
    elif vertical_axis == "y":
        bbx[:, [0, 1, 2]] = bbx[:, [0, 2, 1]]
        bbx_expand[:, [0, 1, 2]] = bbx_expand[:, [0, 2, 1]]

    # Merge views
    merged_views_id = list(set(block_1["views_id"]) | set(block_2["views_id"]))

    # Fetch and save merged point cloud
    block_pcd_filepath = os.path.join(cfg.output_dirpath,
                                      f"block_init_pcd/block_{blocks_info['num_blocks']:03d}_init_pcd.ply")
    num_pts = fetch_local_pcd(cfg.scene_dirpath, block_pcd_filepath, merged_views_id, cfg.scene_scale)

    # Validate merged block
    if num_pts < 2000 or len(merged_views_id) < 20:
        print(f"Warning: Merged block has {num_pts} points and {len(merged_views_id)} views, which may be too few.")

    # Update blocks_info
    new_block_idx = blocks_info["num_blocks"]
    blocks_info[str(new_block_idx)] = {
        "bbx": bbx.tolist(),
        "bbx_expand": bbx_expand.tolist(),
        "views_id": merged_views_id,
        "num_views": len(merged_views_id),
        "num_pts": num_pts,
        "scene_scale": cfg.scene_scale,
        "block_pcd_filepath": block_pcd_filepath
    }
    blocks_info["num_blocks"] += 1

    # Remove original blocks
    del blocks_info[str(block_idx_1)]
    del blocks_info[str(block_idx_2)]

    # Save updated blocks_info
    with open(blocks_info_jsonpath, "w") as json_file:
        json.dump(blocks_info, json_file, indent=4)

    # Visualize updated partition
    plt.figure("Updated Scene Partition", figsize=(8, 8))

    # Load points for visualization
    pts_bin_path = os.path.join(cfg.scene_dirpath, "sparse/0/points3D.bin")
    points3D = read_points3D_binary_(pts_bin_path, scale=cfg.scene_scale)
    points3D_xyz = np.stack([pt.xyz for pt in points3D.values()], axis=0)
    if vertical_axis == "z":
        pts_2d = points3D_xyz[:, [0, 1]]
    elif vertical_axis == "y":
        pts_2d = points3D_xyz[:, [0, 2]]
    else:
        pts_2d = points3D_xyz[:, [1, 2]]

    # Compute camera positions using qvec and tvec
    cam_extrinsics = read_extrinsics_binary(os.path.join(cfg.scene_dirpath, "sparse/0/images.bin"))
    cameras_positions = []
    for view_id in merged_views_id:
        image = cam_extrinsics[view_id]
        rot_mat = qvec2rotmat(image.qvec)
        tvec = image.tvec
        # Construct extrinsic matrix [R | t]
        extrinsic = np.eye(4)
        extrinsic[:3, :3] = rot_mat
        extrinsic[:3, 3] = tvec
        # Camera position in world coordinates: -R^T * t
        cam_pos = -np.dot(rot_mat.T, tvec)
        cameras_positions.append(cam_pos)

    cameras_position_2d = np.stack(cameras_positions, axis=0)[:, [0, 1]] if vertical_axis == "z" else \
        np.stack(cameras_positions, axis=0)[:, [0, 2]] if vertical_axis == "y" else \
            np.stack(cameras_positions, axis=0)[:, [1, 2]]

    plt.scatter(pts_2d[:, 0], pts_2d[:, 1], c='black', s=0.01, label='Points', alpha=0.3)
    plt.scatter(cameras_position_2d[:, 0], cameras_position_2d[:, 1], c='red', s=0.5, label='Camera')

    # Plot all blocks
    for block_id, block_info in blocks_info.items():
        if block_id == "num_blocks":
            continue
        rect = np.array(block_info["bbx"])[:4, :2] if vertical_axis == "z" else \
            np.array(block_info["bbx"])[:4, [0, 2]] if vertical_axis == "y" else \
                np.array(block_info["bbx"])[:4, [1, 2]]
        plot_rectangle(rect, color=np.random.rand(3), text=block_id if block_id == str(new_block_idx) else None)

    plt.axis("equal")
    plt.axis("off")
    plt.savefig(os.path.join(cfg.output_dirpath, "Updated_Partition_Results.png"))
    plt.show()

    print(
        f"Merged blocks {block_idx_1} and {block_idx_2} into new block {new_block_idx} with {num_pts} points and {len(merged_views_id)} views.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Merge two blocks from an existing scene partition.")
    parser.add_argument("--config", "-c", type=str, default="./configs/rubble.yaml", help="config filepath")
    parser.add_argument("--scene_dirpath", "-s", type=str, default=None, help="scene data dirpath")
    parser.add_argument("--output_dirpath", "-o", type=str, default=None, help="optimized result output dirpath")
    parser.add_argument("--merge_blocks", nargs=2, type=int, required=True, help="Two block indices to merge")
    parser.add_argument("--vertical_axis", type=str, default="z", choices=["x", "y", "z"],
                        help="Vertical axis for projection")
    args = parser.parse_args()

    from utils.utils import parse_cfg

    cfg = parse_cfg(args)

    os.makedirs(cfg.output_dirpath, exist_ok=True)
    merge_blocks(cfg, args.merge_blocks[0], args.merge_blocks[1], vertical_axis=args.vertical_axis)