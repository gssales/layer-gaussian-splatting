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

import os
import torch
from random import randint

import torchvision
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state, get_expon_lr_func, plot_colormap
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except:
    FUSED_SSIM_AVAILABLE = False

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False

def training(dataset, opt, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):

    if not SPARSE_ADAM_AVAILABLE and opt.optimizer_type == "sparse_adam":
        sys.exit(f"Trying to use sparse adam but it is not installed, please install the correct rasterizer using pip install [3dgs_accel].")

    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree, opt.init_specular, dataset.cubemap_resol, opt.optimizer_type)
    scene = Scene(dataset, gaussians, shuffle=False)
    gaussians.training_setup(opt)
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    densify_until_iteration = opt.densify_until_iter + opt.longer_prop_iter
    normal_prop_until_iter = opt.normal_prop_until_iter + opt.longer_prop_iter
    color_sabotage_until_iter = opt.color_sabotage_until_iter + opt.longer_prop_iter

    if opt.env_scope_radius > 0:
        center = [float(c) for c in opt.env_scope_center]
        env_scope_center = torch.tensor(center, device='cuda')
        env_scope_radius = opt.env_scope_radius
        refl_mask_loss_weight = 0.4
    def get_outside_msk():
        return None if opt.env_scope_radius <= 0 else \
            torch.sum((gaussians.get_xyz - env_scope_center[None])**2, dim=-1) > env_scope_radius**2

    iter_start = torch.cuda.Event(enable_timing = True)
    iter_end = torch.cuda.Event(enable_timing = True)

    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE 
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=densify_until_iteration)

    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    ema_loss_for_log = 0.0
    ema_Ll1depth_for_log = 0.0
    ema_attenuation_for_log = 0.0
    ema_normal_for_log = 0.0

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, scaling_modifier=scaling_modifer, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception as e:
                network_gui.conn = None

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration > opt.feature_rest_from_iter and iteration % 1000 == 0:
            gaussians.oneupSHdegree()
            
        if iteration > (opt.feature_rest_from_iter + opt.opac_attenuation_from_iter) and iteration % 1000 == 0:
            gaussians.oneupSHopacAttenuationdegree()

        # Pick a random Camera
        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        vind = viewpoint_indices.pop(rand_idx)

        # Render
        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, 
                            use_trained_exp=dataset.train_test_exp, 
                            separate_sh=SPARSE_ADAM_AVAILABLE, 
                            reflection_training=iteration > opt.refl_from_iter, 
                            use_brdf=False, 
                            normal_regularization=opt.lambda_normal > 0,
                            scope_mask=get_outside_msk())
        image, viewspace_point_tensor, visibility_filter, radii = render_pkg["render"], render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]

        if viewpoint_cam.alpha_mask is not None:
            alpha_mask = viewpoint_cam.alpha_mask.cuda()
            image *= alpha_mask

        # Loss
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(image, gt_image)

        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)
        
        if opt.env_scope_radius > 0:
            refls = gaussians.get_specular
            refl_msk_loss = refls[get_outside_msk()].mean()
            loss += refl_mask_loss_weight * refl_msk_loss

            roughness = gaussians.get_roughness
            roughness_msk_loss = roughness[get_outside_msk()].mean()
            loss += refl_mask_loss_weight * roughness_msk_loss

        # Depth regularization
        Ll1depth_pure = 0.0
        if depth_l1_weight(iteration) > 0 and viewpoint_cam.depth_reliable:
            invDepth = render_pkg["inv_depth"]
            mono_invdepth = viewpoint_cam.invdepthmap.cuda()
            depth_mask = viewpoint_cam.depth_mask.cuda()

            Ll1depth_pure = torch.abs((invDepth  - mono_invdepth) * depth_mask).mean()
            Ll1depth = depth_l1_weight(iteration) * Ll1depth_pure 
            loss += Ll1depth
            Ll1depth = Ll1depth.item()
        else:
            Ll1depth = 0

        if viewpoint_cam.mask is not None and gaussians.active_sh_opac_attenuation_degree > 0:
            attenuation = render_pkg["attenuation_map"] # [2,1,H,W]
            mask = viewpoint_cam.mask.cuda() # [1,H,W]
            mask = (mask > 0).unsqueeze(0).repeat(2, 1, 1, 1) # [2,1,H,W]
            ## inside mask should be near 0
            attenuation_inside = attenuation[mask].mean()
            ## outside mask shoulde be > 0
            attenuation_outside = attenuation[~mask].mean()
            attenuation_loss = opt.lambda_attenuation * (attenuation_inside + (1.0 - attenuation_outside))
            loss += attenuation_loss
        else:
            attenuation_loss = torch.tensor(0.0)

        env_scope_mask = render_pkg["env_scope_mask"] if opt.env_scope_radius > 0 else None
         # regularization
        if opt.lambda_normal > 0:
            rend_normal  = render_pkg['normal_map']
            surf_normal = render_pkg['surf_normal']
            normal_error = (1 - (rend_normal * surf_normal).sum(dim=1))[None]
            # if opt.env_scope_radius > 0:
            #     normal_error = normal_error * env_scope_mask
            normal_loss = opt.lambda_normal * (normal_error).mean()
            loss += normal_loss
        else:
            normal_loss = torch.tensor(0.0)

        loss.backward()

        iter_end.record()

        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log
            ema_attenuation_for_log = 0.4 * attenuation_loss.item() + 0.6 * ema_attenuation_for_log
            ema_normal_for_log = 0.4 * normal_loss.item() + 0.6 * ema_normal_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "Loss": f"{ema_loss_for_log:.{7}f}", 
                    "Normal": f"{ema_normal_for_log:.{5}f}",
                    "ATTN": f"{ema_attenuation_for_log:.{5}f}",
                    "Points": f"{len(gaussians.get_xyz)}"
                })
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            render_params = (pipe, background, 1., SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp, iteration > opt.refl_from_iter, False, opt.lambda_normal > 0, get_outside_msk())
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render, render_params, dataset.train_test_exp, render_pkg, vind)
            if (iteration in saving_iterations):
                print("\n[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

            if iteration % 1000 == 0:
                progress_report(iteration, scene, render, render_params)
                opacity_attn = gaussians.get_opacity_attenuation
                print(f"[ITER {iteration}] Opacity attenuation stats: min {opacity_attn.min().item():.4f}, max {opacity_attn.max().item():.4f}, mean {opacity_attn.mean().item():.4f}")
                attenuation = render_pkg["attenuation_map"]
                print(f"[ITER {iteration}] Attenuation map stats: min {attenuation.min().item():.4f}, max {attenuation.max().item():.4f}, mean {attenuation.mean().item():.4f}")
                alpha_map = render_pkg["alpha_map"]
                print(f"[ITER {iteration}] Attenuation map stats: min {alpha_map.min().item():.4f}, max {alpha_map.max().item():.4f}, mean {alpha_map.mean().item():.4f}")

            # Densification
            if iteration < densify_until_iteration:
                # Keep track of max radii in image-space for pruning
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if not opt.no_normal_prop and (opt.refl_from_iter < iteration <= normal_prop_until_iter):
                    densification_interval = opt.densification_interval_when_prop
                else:
                    densification_interval = opt.densification_interval

                if iteration > opt.densify_from_iter and iteration % densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    # size_threshold = None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene.cameras_mean, scene.cameras_extent, size_threshold, radii)

                if not opt.no_normal_prop:
                    opacity_reset_0 = False
                    if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                        opacity_reset_0 = True
                        gaussians.reset_opacity()
                
                    if opt.opac_lr0_interval > 0 and (iteration-500) % opt.opac_lr0_interval == 0 and (opt.refl_from_iter < iteration <= normal_prop_until_iter):
                        gaussians.set_opacity_lr(opt.opacity_lr)

                    if (iteration-500) % 1000 == 0 and (opt.refl_from_iter < iteration <= normal_prop_until_iter):
                        if not opacity_reset_0:
                            outside_msk = get_outside_msk()
                            opacity_old = gaussians.get_opacity
                            opac_mask = (opacity_old > 0.9).flatten()
                            if outside_msk is not None:
                                opac_mask = torch.logical_or(opac_mask, outside_msk)
                            gaussians.reset_opacity(reset_value=0.9, exclusive_msk=opac_mask)

                            refl = gaussians.get_specular
                            scale_mask = (refl < 0.02).flatten()
                            if outside_msk is not None:
                                scale_mask = torch.logical_or(scale_mask, outside_msk)
                            gaussians.reset_scale(enlarge_scale=1.5, exclusive_msk=scale_mask)

                            gaussians.reset_specular()
                            gaussians.reset_roughness()
                            
                            if opt.opac_lr0_interval > 0 and iteration != normal_prop_until_iter:
                                gaussians.set_opacity_lr(0.0)

            if not opt.no_color_prop:
                if (iteration-500) % 1000 == 0 and (opt.refl_from_iter < iteration <= color_sabotage_until_iter):
                    refl = gaussians.get_specular
                    color_mask = (refl > 0.1).flatten()                        
                    outside_msk = get_outside_msk()
                    if outside_msk is not None:
                        color_mask = torch.logical_or(color_mask, outside_msk)
                    gaussians.dist_color(exclusive_msk=color_mask)


            # Optimizer step
            if iteration < opt.iterations:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none = True)
                if use_sparse_adam:
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none = True)
                else:
                    gaussians.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                print("\n[ITER {}] Saving Checkpoint".format(iteration))
                torch.save((gaussians.capture(), iteration), scene.model_path + "/chkpnt" + str(iteration) + ".pth")

def prepare_output_and_logger(args):    
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str=os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
        
    # Set up output folder
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok = True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    # Create Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def progress_report(iteration, scene : Scene, renderFunc, renderArgs):
    report_cams = scene.getTrainCameras()[0::16]
    progress_path = os.path.join(scene.model_path, "progress")
    os.makedirs(progress_path, exist_ok=True)

    render_path = os.path.join(progress_path, "render")
    specular_path = os.path.join(progress_path, "specular")
    roughness_path = os.path.join(progress_path, "roughness")
    refl_color_path = os.path.join(progress_path, "refl_color")
    normal_path = os.path.join(progress_path, "normal")
    surf_normal_path = os.path.join(progress_path, "surf_normal")
    alpha_path = os.path.join(progress_path, "alpha")
    depth_path = os.path.join(progress_path, "depth")
    gaussian_density_path = os.path.join(progress_path, "gaussian_density")
    env_scope_mask_path = os.path.join(progress_path, "env_scope_mask")
    os.makedirs(render_path, exist_ok=True)
    os.makedirs(specular_path, exist_ok=True)
    os.makedirs(roughness_path, exist_ok=True)
    os.makedirs(refl_color_path, exist_ok=True)
    os.makedirs(normal_path, exist_ok=True)
    os.makedirs(surf_normal_path, exist_ok=True)
    os.makedirs(alpha_path, exist_ok=True)
    os.makedirs(depth_path, exist_ok=True)
    os.makedirs(gaussian_density_path, exist_ok=True)
    os.makedirs(env_scope_mask_path, exist_ok=True)

    for vind, cam in enumerate(report_cams):
        render_pkg = renderFunc(cam, scene.gaussians, *renderArgs)

        image = render_pkg["render"]
        layers = render_pkg["render_layers"]
        os.makedirs(os.path.join(render_path, f"view_{vind}"), exist_ok=True)
        torchvision.utils.save_image(image, os.path.join(render_path, f"view_{vind}", f"iter_{iteration}_render.png"))
        torchvision.utils.save_image(layers, os.path.join(render_path, f"view_{vind}", f"iter_{iteration}_render_layers.png"))

        specular_map = render_pkg["specular_map"]
        os.makedirs(os.path.join(specular_path, f"view_{vind}"), exist_ok=True)
        torchvision.utils.save_image(specular_map, os.path.join(specular_path, f"view_{vind}", f"iter_{iteration}_specular_map.png"))

        roughness_map = render_pkg["roughness_map"]
        os.makedirs(os.path.join(roughness_path, f"view_{vind}"), exist_ok=True)
        torchvision.utils.save_image(roughness_map, os.path.join(roughness_path, f"view_{vind}", f"iter_{iteration}_roughness_map.png"))

        refl_color = render_pkg["refl_color"]
        os.makedirs(os.path.join(refl_color_path, f"view_{vind}"), exist_ok=True)
        torchvision.utils.save_image(refl_color, os.path.join(refl_color_path, f"view_{vind}", f"iter_{iteration}_refl_color.png"))

        normal_map = render_pkg["normal_map"]
        normal_map = (normal_map + 1.0) / 2.0
        os.makedirs(os.path.join(normal_path, f"view_{vind}"), exist_ok=True)
        torchvision.utils.save_image(normal_map, os.path.join(normal_path, f"view_{vind}", f"iter_{iteration}_normal_map.png"))

        surf_normal = render_pkg["surf_normal"]
        surf_normal = (surf_normal + 1.0) / 2.0
        os.makedirs(os.path.join(surf_normal_path, f"view_{vind}"), exist_ok=True)
        torchvision.utils.save_image(surf_normal, os.path.join(surf_normal_path, f"view_{vind}", f"iter_{iteration}_surf_normal.png"))

        alpha_map = render_pkg["alpha_map"]
        image_alpha = render_pkg["image_alpha"]
        attenuation_map = render_pkg["attenuation_map"].clamp(0.0, 1.0)
        os.makedirs(os.path.join(alpha_path, f"view_{vind}"), exist_ok=True)
        torchvision.utils.save_image(alpha_map, os.path.join(alpha_path, f"view_{vind}", f"iter_{iteration}_alpha_map.png"))
        torchvision.utils.save_image(image_alpha, os.path.join(alpha_path, f"view_{vind}", f"iter_{iteration}_image_alpha.png"))
        torchvision.utils.save_image(attenuation_map, os.path.join(alpha_path, f"view_{vind}", f"iter_{iteration}_attenuation_map.png"))

        alpha_compose = 1 - alpha_map[1]
        depth = render_pkg["depth"]
        depth_img = depth[0] * alpha_compose + depth[1]
        depth_img = depth_img.permute(1, 2, 0)
        depth_img = plot_colormap(depth_img.cpu().numpy(), cmap='turbo', vmax=None)
        os.makedirs(os.path.join(depth_path, f"view_{vind}"), exist_ok=True)
        torchvision.utils.save_image(depth/depth.max(), os.path.join(depth_path, f"view_{vind}", f"iter_{iteration}_depth.png"))
        torchvision.utils.save_image(depth_img, os.path.join(depth_path, f"view_{vind}", f"iter_{iteration}_depth_colormap.png"))

        inv_depth = render_pkg["inv_depth"]#.permute(1, 2, 0)
        if inv_depth is not None:
            torchvision.utils.save_image(inv_depth, os.path.join(depth_path, f"view_{vind}", f"iter_{iteration}_inv_depth.png"))

        depth_stats = render_pkg["depth_stats"]
        mean_depth = depth_stats[..., 0]
        mean_depth = plot_colormap(mean_depth.cpu().numpy(), cmap='turbo', vmax=None)
        max_depth = depth_stats[..., 1]
        max_depth = plot_colormap(max_depth.cpu().numpy(), cmap='turbo', vmax=None)
        torchvision.utils.save_image(mean_depth, os.path.join(depth_path, f"view_{vind}", f"iter_{iteration}_mean_depth.png"))
        torchvision.utils.save_image(max_depth, os.path.join(depth_path, f"view_{vind}", f"iter_{iteration}_max_depth.png"))

        gaussian_density = render_pkg["gaussian_density"]
        gaussian_density_img = gaussian_density.permute(1, 2, 0)
        gaussian_density_img = plot_colormap(gaussian_density_img.cpu().numpy(), cmap='turbo', vmax=None)
        os.makedirs(os.path.join(gaussian_density_path, f"view_{vind}"), exist_ok=True)
        torchvision.utils.save_image(gaussian_density_img, os.path.join(gaussian_density_path, f"view_{vind}", f"iter_{iteration}_gaussian_density.png"))

        env_scope_mask = render_pkg["env_scope_mask"]
        os.makedirs(os.path.join(env_scope_mask_path, f"view_{vind}"), exist_ok=True)
        torchvision.utils.save_image(env_scope_mask, os.path.join(env_scope_mask_path, f"view_{vind}", f"iter_{iteration}_env_scope_mask.png"))


def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs, train_test_exp, render_pkg, vind):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # Report test and samples of training set
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras' : scene.getTestCameras()}, 
                              {'name': 'train', 'cameras' : [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if train_test_exp:
                        image = image[..., image.shape[-1] // 2:]
                        gt_image = gt_image[..., gt_image.shape[-1] // 2:]
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        torch.cuda.empty_cache()

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument('--disable_viewer', action='store_true', default=False)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("Optimizing " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    # Start GUI server, configure and run training
    if not args.disable_viewer:
        network_gui.init(args.ip, args.port)
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    training(lp.extract(args), op.extract(args), pp.extract(args), args.test_iterations, args.save_iterations, args.checkpoint_iterations, args.start_checkpoint, args.debug_from)

    # All done
    print("\nTraining complete.")
