import os
import cv2
import json
import time
import torch
import shutil
import random
import argparse
import numpy as np
from tqdm import tqdm
from gaussian_renderer import cityRender, radeRender
from utils.image_utils import psnr
from utils.general_utils import get_expon_lr_func
from utils.loss_utils import l1_loss, ssim, src2ref, loss_reproj
from scene.cameras import get_render_camera
from scene.gaussian_model import GaussianModel
from scene.scene_loader import SceneDataset, Scene
from utils.utils import parse_cfg, cal_local_cam_extent, save_cfg, read_pcdfile, visual_image_rendered
from torch.utils.tensorboard import SummaryWriter
try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except:
    FUSED_SSIM_AVAILABLE = False

# 导入 AppearanceEmbeddingModel（假设在 gaussian_renderer 中定义）
from scene.appearance_model import AppearanceEmbeddingModel
from arguments import PipelineParams
from utils.graphics_utils import point_double_to_normal, depth_double_to_normal

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

def L1_loss_appearance(image, gt_image, gaussians, view_idx, return_transformed_image=False):
    appearance_embedding = gaussians.get_appearance_embedding(view_idx)
    # center crop the image
    origH, origW = image.shape[1:]
    H = origH // 32 * 32
    W = origW // 32 * 32
    left = origW // 2 - W // 2
    top = origH // 2 - H // 2
    crop_image = image[:, top:top + H, left:left + W]
    crop_gt_image = gt_image[:, top:top + H, left:left + W]

    # down sample the image
    crop_image_down = \
    torch.nn.functional.interpolate(crop_image[None], size=(H // 32, W // 32), mode="bilinear", align_corners=True)[0]

    crop_image_down = \
    torch.cat([crop_image_down, appearance_embedding[None].repeat(H // 32, W // 32, 1).permute(2, 0, 1)], dim=0)[None]
    mapping_image = gaussians.appearance_network(crop_image_down)
    transformed_image = mapping_image * crop_image
    if not return_transformed_image:
        return l1_loss(transformed_image, crop_gt_image)
    else:
        transformed_image = \
        torch.nn.functional.interpolate(transformed_image, size=(origH, origW), mode="bilinear", align_corners=True)[0]
        return transformed_image

def extract(self, args):
    group = GroupParams()
    for arg in vars(args).items():
        if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
            setattr(group, arg[0], arg[1])
    return group

def training_setup(local_gaussian, appearance_model, cfg, device):
    optimizers, schedulers = [], []
    # GaussianModel 优化器
    local_gaussian.training_setup(cfg)
    optimizers.append(local_gaussian.optimizer)
    # AppearanceEmbeddingModel 优化器
    embedding_optimizer = torch.optim.Adam(
        [{"params": appearance_model.embedding.parameters(), "name": "embedding"}],
        lr=cfg.embedding_lr_init if hasattr(cfg, 'embedding_lr_init') else 2e-3,
        eps=1e-15
    )
    network_optimizer = torch.optim.Adam(
        [{"params": appearance_model.network.parameters(), "name": "network"}],
        lr=cfg.network_lr_init if hasattr(cfg, 'network_lr_init') else 2e-3,
        eps=1e-15
    )
    optimizers.extend([embedding_optimizer, network_optimizer])
    # 学习率调度器
    embedding_scheduler = torch.optim.lr_scheduler.LambdaLR(
        embedding_optimizer,
        lr_lambda=lambda step: 0.1 ** min(max(step - cfg.warmup_steps, 0) / cfg.max_steps, 1)
    )
    network_scheduler = torch.optim.lr_scheduler.LambdaLR(
        network_optimizer,
        lr_lambda=lambda step: 0.1 ** min(max(step - cfg.warmup_steps, 0) / cfg.max_steps, 1)
    )
    schedulers.extend([embedding_scheduler, network_scheduler])
    return optimizers, schedulers


def reconstruct(cfg, pipe, block_id, block_bbx_expand, views_info_list, init_pcd, eval_views_info=None,
                device=torch.device("cuda")):
    block_bbx = block_bbx_expand
    pp = pipe.extract(cfg)

    tb_writer = SummaryWriter(cfg.output_dirpath)  # tensorboard writer
    # tb_writer = None
    print("Reconstructing block {}, ".format(block_id), "Num block views: ", len(views_info_list))
    point_cloud_path = os.path.join(cfg.output_dirpath, "point_cloud")

    # 加载外观组
    appearance_groups_path = os.path.join(cfg.scene_dirpath, "appearance_groups.json")
    if not os.path.exists(appearance_groups_path):
        raise FileNotFoundError(f"appearance_groups.json not found at {appearance_groups_path}")
    with open(appearance_groups_path, "r") as f:
        appearance_groups = json.load(f)
    # 创建图像到外观 ID 的映射
    image_to_appearance_id = {}
    appearance_id = 0
    for group_key, image_list in appearance_groups.items():
        for image_name in image_list:
            image_to_appearance_id[os.path.basename(image_name)] = appearance_id
        appearance_id += 1
    n_appearances = len(appearance_groups)
    print(f"Loaded {n_appearances} appearance groups")

    # local gaussian definition
    local_gaussian = GaussianModel(sh_degree=cfg.sh_degree, appearance_feature_dims=cfg.appearance_feature_dims)
    # 初始化 AppearanceEmbeddingModel
    appearance_model = AppearanceEmbeddingModel(
        n_gaussian_feature_dims=cfg.appearance_feature_dims,
        n_appearance_embedding_dims=32,
        n_appearances=n_appearances,  # 动态设置
        is_view_dependent=True
    ).to(device)
    bg_color = [1, 1, 1] if cfg.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device=device)
    bg = torch.rand((3), device=device) if cfg.random_background else background
    kernel_size = cfg.kernel_size

    # setting block optimization hyper params
    num_views = len(views_info_list)
    cfg.position_lr_max_steps = cfg.iterations
    cfg.densify_until_iter = cfg.iterations // 2
    cfg.opacity_reset_interval = max(cfg.iterations//10, 3000)
    save_cfg(cfg, block_id)

    # scene_dataset definition
    scene_dataset = SceneDataset(views_info_list, cfg.image_scale, cfg.scene_scale, cfg.iterations * cfg.batch_size,
                                 preload=cfg.preload)
    scene_dataloader = torch.utils.data.DataLoader(scene_dataset, batch_size=cfg.batch_size, shuffle=True,
                                                   num_workers=cfg.num_workers, drop_last=False, pin_memory=True)
    if eval_views_info is not None:
        eval_dataset = SceneDataset(eval_views_info, cfg.image_scale, cfg.scene_scale)
        eval_dataloader = torch.utils.data.DataLoader(eval_dataset, batch_size=1, shuffle=False,
                                                      num_workers=cfg.num_workers, drop_last=False)

    # initialize local gaussian
    scene_extent = cal_local_cam_extent(views_info_list)
    print("Scene extent: ", scene_extent)
    local_gaussian.create_from_pcd(init_pcd, scene_extent)
    # 设置优化器和调度器
    optimizers, schedulers = training_setup(local_gaussian, appearance_model, cfg, device)

    depth_l1_weight = get_expon_lr_func(cfg.depth_l1_weight_init, cfg.depth_l1_weight_final, max_steps=cfg.iterations)
    reproj_l1_weight = get_expon_lr_func(cfg.reproj_l1_weight_init, cfg.reproj_l1_weight_final,
                                         max_steps=cfg.iterations)

    start_time = time.time()
    # optimization process
    for iter_idx, view_info in enumerate(tqdm(scene_dataloader, desc="Reconstructing:{}".format(block_id))):
        iteration = iter_idx + 1
        local_gaussian.update_learning_rate(iteration)
        if iteration % 1000 == 0: local_gaussian.oneupSHdegree()
        batch_sample_num = view_info["extrinsic"].shape[0]

        batch_cameras = []
        for sample_idx in range(batch_sample_num):
            extrinsic = view_info["extrinsic"][sample_idx].to(device)
            intrinsic = view_info["intrinsic"][sample_idx].to(device)
            image_height = view_info["image_height"][sample_idx].item()
            image_width = view_info["image_width"][sample_idx].item()
            cam = get_render_camera(image_height, image_width, extrinsic, intrinsic)
            batch_cameras.append(cam)

        if cfg.disable_filter3D:
            local_gaussian.reset_3D_filter()
        else:
            # 关键：这里一次性把 batch 的相机集合传进去
            local_gaussian.compute_3D_filter(cameras=batch_cameras)

        require_depth = True
        require_coord = False
        cfg.regularization_from_iter = max(cfg.warmup_steps + 500,
                                           int(0.4 * cfg.iterations))
        reg_kick_on = iteration >= cfg.regularization_from_iter

        batch_total_loss = torch.zeros((), device=device)
        # render image and accumulate loss grad among batch
        for sample_idx in range(0, batch_sample_num):

            loss = torch.zeros((), device=device)
            rgb_loss = torch.zeros((), device=device)
            depth_loss = torch.zeros((), device=device)
            normal_loss = torch.zeros((), device=device)

            extrinsic = view_info["extrinsic"][sample_idx].to(device)
            intrinsic = view_info["intrinsic"][sample_idx].to(device)
            image_height, image_width = view_info["image_height"][sample_idx].item(), view_info["image_width"][
                sample_idx].item()
            image_gt = view_info["image"][sample_idx].to(device)
            camera_render = get_render_camera(image_height, image_width, extrinsic, intrinsic)
            pseudo_normal = view_info["normal"][sample_idx].to(device)

            # 这里是外观建模
            image_name = view_info.get("image_name", f"image_{sample_idx}.jpg")  # 确保 image_name 存在
            appearance_id = image_to_appearance_id.get(os.path.basename(image_name), 0)  # 动态获取 appearance_id

            view_idx = view_info["view_idx"][sample_idx].item()

            city_render_pkg = cityRender(
                camera_render,
                local_gaussian,
                cfg,
                bg,
                appearance_id=appearance_id,  # 动态传递
                warm_up=iteration <= cfg.warmup_steps,
                appearance_model=appearance_model
            )

            rade_render_pkg = radeRender(camera_render, local_gaussian, cfg, bg, kernel_size,
                                require_coord=require_coord and reg_kick_on,
                                require_depth=require_depth and reg_kick_on)

            image_rendered = city_render_pkg["render"]

            # calculate photo loss
            l1_loss_photo = l1_loss(image_rendered, image_gt)
            # l1_loss_photo = L1_loss_appearance(image_rendered, image_gt, local_gaussian, view_idx)

            if FUSED_SSIM_AVAILABLE:
                ssim_value = fused_ssim(image_rendered.unsqueeze(0), image_gt.unsqueeze(0))
            else:
                ssim_value = ssim(image_rendered, image_gt)
            loss_photo = (1.0 - cfg.lambda_dssim) * l1_loss_photo + cfg.lambda_dssim * (1.0 - ssim_value)

            loss_scaling = local_gaussian.get_scaling.prod(dim=1).mean()
            rgb_loss = loss_photo + 0.01 * loss_scaling
            loss = loss + rgb_loss

            # calculate depth loss
            if cfg.depth_inv_loss and not isinstance(view_info["depth_inv"][sample_idx], str):
                # 1. 从渲染器获取深度图。在透视投影中，这通常是“视深”或“Z-buffer深度”，其值与距离成非线性关系。
                depth_rendered_inv = city_render_pkg["depth"].squeeze(0)
                # 3. 读取真值。注意：这里假设 view_info["depth_inv"][sample_idx] 存储的已经是“反深度真值”
                depth_gt_inv = view_info["depth_inv"][sample_idx].to(device)
                # 4. 计算L1损失：直接在“反深度值”上计算绝对差
                l1_loss_depth = torch.abs(depth_gt_inv - depth_rendered_inv).mean()
                depth_loss = depth_l1_weight(iteration) * l1_loss_depth
                loss = loss + depth_loss

            lambda_pseudo_normal = cfg.lambda_pseudo_normal
            if reg_kick_on:
                # lambda_depth_normal = cfg.lambda_depth_normal
                #
                # if require_depth:
                #     rendered_expected_depth: torch.Tensor = rade_render_pkg["expected_depth"]
                #     rendered_median_depth: torch.Tensor = rade_render_pkg["median_depth"]
                #     rendered_normal: torch.Tensor = rade_render_pkg["normal"]
                #     depth_middepth_normal = depth_double_to_normal(camera_render, rendered_expected_depth,
                #                                                    rendered_median_depth)
                # else:
                #     rendered_expected_coord: torch.Tensor = rade_render_pkg["expected_coord"]
                #     rendered_median_coord: torch.Tensor = rade_render_pkg["median_coord"]
                #     rendered_normal: torch.Tensor = rade_render_pkg["normal"]
                #     depth_middepth_normal = point_double_to_normal(camera_render, rendered_expected_coord,
                #                                                    rendered_median_coord)
                # depth_ratio = 0.6
                #
                # normal_error_map = (1 - (rendered_normal.unsqueeze(0) * depth_middepth_normal).sum(dim=1))
                # depth_normal_loss = (1 - depth_ratio) * normal_error_map[0].mean() + depth_ratio * normal_error_map[
                #     1].mean()
                # # pseudo_normal = pseudo_normal.permute(1, 2, 0)
                # pseudo_depth_normal_loss = ((pseudo_normal - rendered_normal).abs().sum(0)).mean()

                # ---- minimal patch ----
                import torch.nn.functional as F

                lambda_depth_normal = cfg.lambda_depth_normal

                if require_depth:
                    rendered_expected_depth: torch.Tensor = rade_render_pkg["expected_depth"]
                    rendered_median_depth: torch.Tensor = rade_render_pkg["median_depth"]
                    rendered_normal: torch.Tensor = rade_render_pkg["normal"]
                    depth_middepth_normal = depth_double_to_normal(camera_render,
                                                                   rendered_expected_depth,
                                                                   rendered_median_depth)
                else:
                    rendered_expected_coord: torch.Tensor = rade_render_pkg["expected_coord"]
                    rendered_median_coord: torch.Tensor = rade_render_pkg["median_coord"]
                    rendered_normal: torch.Tensor = rade_render_pkg["normal"]
                    depth_middepth_normal = point_double_to_normal(camera_render,
                                                                   rendered_expected_coord,
                                                                   rendered_median_coord)

                depth_ratio = 0.6

                # 1) 法线单位化（避免梯度爆）
                rendered_normal = F.normalize(rendered_normal, dim=0, eps=1e-6)
                depth_middepth_normal = F.normalize(depth_middepth_normal, dim=1, eps=1e-6)

                # 2) 构建简单的“漂浮掩码”权重 w
                rel_dev = (rendered_expected_depth - rendered_median_depth).abs() / (rendered_median_depth + 1e-6)
                q75 = torch.quantile(rel_dev.detach().flatten(), 0.75)
                w = (rel_dev > q75).float()
                alpha = rade_render_pkg.get("alpha", None)
                if alpha is not None:
                    w = w * alpha.clamp(0, 1)
                w_sum = w.sum().detach()
                w = (w / (w_sum + 1e-6)).detach()

                # 3) 用 w 做加权均值，替代原来的 .mean()
                normal_error_map = 1 - (rendered_normal.unsqueeze(0) * depth_middepth_normal).sum(dim=1)
                depth_normal_loss = ((1 - depth_ratio) * (w * normal_error_map[0]).sum() +
                                     depth_ratio * (w * normal_error_map[1]).sum())

                pseudo_n = F.normalize(pseudo_normal, dim=0, eps=1e-6)
                pseudo_depth_normal_loss = (w * (pseudo_n - rendered_normal).abs().sum(0)).sum()
                # ---- end patch ----
            else:
                lambda_depth_normal = 0
                depth_normal_loss = torch.tensor([0], dtype=torch.float32, device="cuda")
                pseudo_depth_normal_loss = torch.tensor([0], dtype=torch.float32, device="cuda")

            normal_loss = depth_normal_loss * lambda_depth_normal + pseudo_depth_normal_loss * lambda_pseudo_normal
            loss = loss + normal_loss

            # generate and render dummy view
            if cfg.pesudo_loss and iteration > cfg.pesudo_loss_start:
                depth_rendered = (1.0 / (city_render_pkg["depth"] + 1e-8)).squeeze(0)
                disturb = torch.tensor((0.05 * image_width * torch.median(depth_rendered) / intrinsic[0, 0], 0.0, 0.0),
                                       device=device)
                dummy_camera = get_render_camera(image_height, image_width, extrinsic, intrinsic, disturb=disturb)
                dummy_render_pkg = cityRender(
                    dummy_camera,
                    local_gaussian,
                    cfg,
                    bg,
                    appearance_id=appearance_id,  # 动态传递
                    warm_up=iteration <= cfg.warmup_steps
                )
                dummy_rendered = torch.clamp(dummy_render_pkg["render"], 0.0, 1.0)
                dummy_depth_rendered = (1.0 / (dummy_render_pkg["depth"] + 1e-8)).squeeze(0)

                reprojected_depth, reprojected_image = src2ref(camera_render.intrinsic, camera_render.extrinsic,
                                                               depth_rendered,
                                                               dummy_camera.intrinsic, dummy_camera.extrinsic,
                                                               dummy_depth_rendered, dummy_rendered)
                loss_reproj_photo = loss_reproj(reprojected_depth, reprojected_image, image_gt)
                loss += reproj_l1_weight(iteration) * loss_reproj_photo

            batch_total_loss = batch_total_loss + loss / float(batch_sample_num)
            loss.backward()

        with torch.no_grad():
            # Densification and Prune
            viewspace_point_tensor, visibility_filter, radii = city_render_pkg["viewspace_points"], city_render_pkg[
                "visibility_filter"], city_render_pkg["radii"]
            if iteration < cfg.densify_until_iter:
                local_gaussian.max_radii2D[visibility_filter] = torch.max(local_gaussian.max_radii2D[visibility_filter], radii[visibility_filter])
                local_gaussian.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > cfg.densify_from_iter and iteration % cfg.densification_interval == 0:
                    # 这里原本是500
                    size_threshold = 500 if iteration > cfg.opacity_reset_interval else None
                    block_bbx_ = block_bbx if cfg.densify_only_in_block else None
                    local_gaussian.densify_and_prune(cfg.densify_grad_threshold, cfg.min_opacity, scene_extent,
                                                     size_threshold, block_bbx_)
                    if cfg.disable_filter3D:
                        local_gaussian.reset_3D_filter()
                    else:
                        local_gaussian.compute_3D_filter(cameras=batch_cameras)

                if iteration % cfg.opacity_reset_interval == 0 and iteration > cfg.densify_from_iter:
                    local_gaussian.reset_opacity()

            if iteration % 100 == 0 and iteration > cfg.densify_until_iter and not cfg.disable_filter3D:
                if iteration < cfg.iterations - 100:
                    local_gaussian.compute_3D_filter(cameras=batch_cameras)

            # Optimizer step
            for optimizer in optimizers:
                optimizer.step()
            for optimizer in optimizers:
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers:
                scheduler.step()

############################################################### logger writer
            if tb_writer:
                tb_writer.add_scalar("block_{}/loss".format(block_id), loss.item(), iteration)
                tb_writer.add_scalar("block_{}/Npts".format(block_id), local_gaussian.get_xyz.shape[0], iteration)
                if cfg.depth_inv_loss and not isinstance(view_info["depth_inv"][sample_idx], str):
                    tb_writer.add_scalar("block_{}/loss_depth".format(block_id), l1_loss_depth.item(), iteration)
                if cfg.pesudo_loss and iteration > cfg.pesudo_loss_start:
                    tb_writer.add_scalar("block_{}/loss_reproj_photo".format(block_id), loss_reproj_photo.item(),
                                         iteration)
                # evaluate PSNR on train and eval view
            if iteration % 2000 == 0:
                psnr_train_acc = 0.0
                for idx, view_info in enumerate(scene_dataloader):
                    if idx >= 5: break
                    batch_sample_num = view_info["extrinsic"].shape[0]
                    for sample_idx in range(0, batch_sample_num):
                        extrinsic = view_info["extrinsic"][sample_idx].to(device)
                        intrinsic = view_info["intrinsic"][sample_idx].to(device)
                        image_height, image_width = view_info["image_height"][sample_idx].item(), \
                            view_info["image_width"][sample_idx].item()
                        image_gt = view_info["image"][sample_idx].to(device)
                        image_name = view_info.get("image_name", f"image_{sample_idx}.jpg")
                        appearance_id = image_to_appearance_id.get(os.path.basename(image_name), 0)
                        camera_render = get_render_camera(image_height, image_width, extrinsic, intrinsic)
                        render_pkg = cityRender(
                            camera_render,
                            local_gaussian,
                            cfg,
                            bg,
                            appearance_id=appearance_id,
                            warm_up=iteration <= cfg.warmup_steps
                        )
                        image_rendered = render_pkg["render"]
                        psnr_train_acc += psnr(image_rendered, image_gt).mean()
                if tb_writer: tb_writer.add_scalar("block_{}/train-PSNR".format(block_id),
                                                   psnr_train_acc / 5 / cfg.batch_size, iteration)

                if eval_views_info is not None:
                    psnr_eval_acc = 0.0
                    for idx, view_info in enumerate(eval_dataloader):
                        extrinsic = view_info["extrinsic"].squeeze(0).to(device)
                        intrinsic = view_info["intrinsic"].squeeze(0).to(device)
                        image_height, image_width = view_info["image_height"].item(), view_info["image_width"].item()
                        image_gt = view_info["image"].squeeze(0).to(device)
                        image_name = view_info.get("image_name", f"image_{idx}.jpg")
                        appearance_id = image_to_appearance_id.get(os.path.basename(image_name), 0)
                        camera_render = get_render_camera(image_height, image_width, extrinsic, intrinsic)
                        render_pkg = cityRender(
                            camera_render,
                            local_gaussian,
                            cfg,
                            bg,
                            appearance_id=appearance_id,
                            warm_up=iteration <= cfg.warmup_steps
                        )
                        image_rendered = render_pkg["render"]
                        psnr_eval_acc += psnr(image_rendered, image_gt).mean()
                    if tb_writer: tb_writer.add_scalar("block_{}/eval-PSNR".format(block_id),
                                                       psnr_eval_acc / len(eval_dataset), iteration)
                    tb_writer.add_scalar("block_{}/Npts".format(block_id), local_gaussian.get_xyz.shape[0], iteration)
#############################################################################


            # save result_gs_ply
            if iteration == cfg.iterations:
                end_time = time.time()
                local_gaussian.save_ply(
                    os.path.join(point_cloud_path, str(block_id), "point_cloud_{:03d}.ply".format(iteration)))

    print("Block {} optimize finished, total num pts: {}".format(block_id, local_gaussian.get_xyz.shape[0]))
    elapsed_time = end_time - start_time
    with open(os.path.join(cfg.output_dirpath, "time_consumption.txt"), "a") as file:
        file.write(
            "block_id: {}, total num pts: {}, elapsed_time:{:.6f}s\n".format(block_id, local_gaussian.get_xyz.shape[0],
                                                                             elapsed_time))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reconstruction Process of View-based Gaussian Splating.")
    parser.add_argument("--config", "-c", type=str, default="./configs/rubble.yaml", help="config filepath")
    parser.add_argument("--scene_dirpath", "-s", type=str, default=None, help="scene data dirpath")
    parser.add_argument("--output_dirpath", "-o", type=str, default=None, help="optimized result output dirpath")
    parser.add_argument("--block_ids", "-b", nargs="+", type=int, default=None)
    args = parser.parse_args()
    cfg = parse_cfg(args)
    pp = PipelineParams(parser)

    # 添加外观相关配置参数
    cfg.appearance_feature_dims = 64
    cfg.appearance_feature_lr_init = 2e-3
    cfg.embedding_lr_init = 2e-3
    cfg.network_lr_init = 1e-3
    cfg.warmup_steps = 2000
    cfg.max_steps = cfg.iterations

    scene = Scene(cfg.scene_dirpath, evaluate=cfg.evaluate, scene_scale=cfg.scene_scale)
    os.makedirs(cfg.output_dirpath, exist_ok=True)
    shutil.copy(args.config, os.path.join(cfg.output_dirpath, "config.yaml"))

    ############################ reconstructing block by block ############################
    blocks_info_jsonpath = os.path.join(cfg.output_dirpath, "blocks_info.json")
    with open(blocks_info_jsonpath, "r") as json_file:
        blocks_info = json.load(json_file)
    num_blocks = blocks_info["num_blocks"]
    block_ids = args.block_ids if args.block_ids is not None else range(0, num_blocks)
    for block_id in block_ids:
        block_info = blocks_info[str(block_id)]
        pcd_filepath = block_info["block_pcd_filepath"]
        block_bbx_expand = np.array(block_info["bbx_expand"])
        pcd = read_pcdfile(pcd_filepath)
        views_info_list = [scene.views_info[view_id] for view_id in block_info["views_id"]]
        eval_views_info = None
        reconstruct(cfg, pp, block_id, block_bbx_expand, views_info_list, pcd, eval_views_info)