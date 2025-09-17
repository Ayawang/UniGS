#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import math
from arguments.dual_import import RadeGSSettings, RadeGSRasterizer, CitySettings, CityRasterizer

from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh


def cityRender(viewpoint_camera,
           pc: GaussianModel,
           pipe, bg_color: torch.Tensor,
           scaling_modifier=1.0,
           require_coord: bool = True,
           require_depth: bool = True,
           separate_sh=False,
           override_color=None,
           use_trained_exp=False,
           appearance_id=0,
           warm_up=False,
           appearance_model=None):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!
    """

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    raster_settings = CitySettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        antialiasing=pipe.antialiasing
    )

    rasterizer = CityRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points

    cov3D_precomp = None
    scales = pc.get_scaling
    opacity = pc.get_opacity
    rotations = pc.get_rotation

    # === 颜色计算 ===
    if override_color is None:
        # 初始化 radii
        radii = torch.zeros((means3D.shape[0]), dtype=torch.float, device="cuda")
        visibility_filter = radii > 0

        if means3D.shape[0] > 0:
            temp_colors = torch.zeros_like(means3D, device="cuda")
            _, radii, _ = rasterizer(
                means3D=means3D,
                means2D=means2D,
                shs=None,
                colors_precomp=temp_colors,
                opacities=opacity,
                scales=scales,
                rotations=rotations,
                cov3D_precomp=cov3D_precomp
            )
            visibility_filter = radii > 0

        # 计算视线方向
        if visibility_filter.any():
            detached_xyz = pc.get_xyz.detach()[visibility_filter]
            view_directions = detached_xyz - viewpoint_camera.camera_center
            view_directions = torch.nn.functional.normalize(view_directions, dim=-1)
        else:
            view_directions = None

        # 颜色逻辑
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
            base_rgbs = torch.clamp_min(eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized) + 0.5, 0.0)
        else:
            base_rgbs = torch.zeros_like(pc.get_xyz, device="cuda")

        if warm_up or appearance_model is None:
            colors_precomp = base_rgbs
            shs = None
        else:
            colors_precomp = torch.zeros_like(pc.get_xyz, device="cuda")
            if visibility_filter.any():
                rgb_offsets = appearance_model(
                    pc.get_appearance_features[visibility_filter],
                    torch.tensor([appearance_id], device="cuda"),
                    view_directions
                ) * 0.5  # 缩放到 [-0.5, 0.5]
                colors_precomp[visibility_filter] = torch.clamp(base_rgbs[visibility_filter] + rgb_offsets, 0, 1)
            shs = None
    else:
        colors_precomp = override_color
        shs = None

    rendered_image, radii, depth_image = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp
    )

    torch.cuda.synchronize()
    visibility_filter = radii > 0

    return {
        "render": rendered_image,
        "viewspace_points": screenspace_points,
        "visibility_filter": radii > 0,
        "radii": radii,
        "depth": depth_image
    }

def radeRender(viewpoint_camera,
           pc: GaussianModel,
           pipe, bg_color: torch.Tensor,
           kernel_size,
           scaling_modifier=1.0,
           require_coord: bool = True,
           require_depth: bool = True):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!
    """

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    raster_settings = RadeGSSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        kernel_size=kernel_size,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        require_coord=require_coord,
        require_depth=require_depth,
        debug=pipe.debug
    )

    rasterizer = RadeGSRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points

    scales = pc.get_scaling
    opacity = pc.get_opacity
    rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = pc.get_features
    colors_precomp = None

    try:
        rendered_image, radii, rendered_expected_coord, rendered_median_coord, rendered_expected_depth, rendered_median_depth, rendered_alpha, rendered_normal = rasterizer(
            means3D=means3D,
            means2D=means2D,
            shs=shs,
            colors_precomp=None,
            opacities=opacity,
            scales=scales,
            rotations=rotations,
            cov3D_precomp=None)
        torch.cuda.synchronize()
        visibility_filter = radii > 0  # This line may trigger the error
        return {"render": rendered_image, "mask": rendered_alpha, "expected_coord": rendered_expected_coord,
                "median_coord": rendered_median_coord, "expected_depth": rendered_expected_depth,
                "median_depth": rendered_median_depth, "viewspace_points": means2D,
                "visibility_filter": visibility_filter, "radii": radii, "normal": rendered_normal}
    except RuntimeError as e:
        # Print debug info only on error
        for name, tensor in [("means3D", means3D), ("means2D", means2D), ("scales", scales), ("opacity", opacity),
                             ("rotations", rotations), ("shs", shs)]:
            print(
                f"Error at iteration: {name} shape: {tensor.shape}, min: {torch.min(tensor).item()}, max: {torch.max(tensor).item()}")
            print(
                f"Error at iteration: {name} NaN: {torch.isnan(tensor).any().item()}, Inf: {torch.isinf(tensor).any().item()}")
        print(
            f"Error at iteration: Radii shape: {radii.shape}, min: {torch.min(radii).item()}, max: {torch.max(radii).item()}")
        print(
            f"Error at iteration: Radii NaN: {torch.isnan(radii).any().item()}, Inf: {torch.isinf(radii).any().item()}")
        raise e  # Re-raise to preserve traceback
