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

from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render_surfel, network_gui
from gaussian_renderer.render_2dgs import render_2dgs
import sys
from scene import Scene, GaussianSurfelModel
from utils.general_utils import get_pruning_rate_func, safe_state, get_expon_lr_func, colormap
import uuid
from tqdm import tqdm
from utils.image_utils import psnr, render_net_image_surfel
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams, load_yaml_config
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

view_render_options = ['Render', 'Base Layers', 'Alpha', 'Normal', 'Depth']
max_layers = 2
def network_viewer(dataset, opt, iteration, gaussians, pipe, bg):
    if network_gui.conn == None:
        network_gui.try_connect(view_render_options, max_layers)
    while network_gui.conn != None:
        try:
            net_image_bytes = None
            custom_cam, do_training, keep_alive, scaling_modifer, render_mode, layer = network_gui.receive_monitor()
            if custom_cam != None:
                render_pkg = render_surfel(custom_cam, gaussians, pipe, bg, scaling_modifier=scaling_modifer, 
                        use_trained_exp=dataset.train_test_exp,
                        reflection_training=iteration > opt.refl_from_iter, 
                        use_brdf=False, 
                        normal_regularization=opt.lambda_normal > 0)
                net_image = render_net_image_surfel(render_pkg, view_render_options, render_mode, max_layers, layer)
                net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
            metrics_dict = {
                "#": gaussians.get_opacity.shape[0],
                "it": iteration
                # Add more metrics as needed
            }
            network_gui.send(net_image_bytes, dataset.source_path, metrics_dict)
            if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                break
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"Viewer communication failed: {e}")

            if network_gui.conn is not None:
                network_gui.conn.close()
                network_gui.conn = None

def training(dataset, opt: OptimizationParams, pipe, testing_iterations, saving_iterations, checkpoint_iterations, checkpoint, debug_from):

    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianSurfelModel(dataset.sh_degree, init_cubemap_resol=dataset.cubemap_resol)
    scene = Scene(dataset, gaussians)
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

    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)

    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    ema_loss_for_log = 0.0
    ema_Ll1depth_for_log = 0.0
    ema_normal_for_log = 0.0

    progress_bar = tqdm(range(first_iter, opt.iterations), 
                        desc="Training progress",
                        position=1,
                        dynamic_ncols=True)
    first_iter += 1
    for iteration in range(first_iter, opt.iterations + 1):
        network_viewer(dataset, opt, iteration, gaussians, pipe, background)

        iter_start.record()

        gaussians.update_learning_rate(iteration)

        # Every 1000 its we increase the levels of SH up to a maximum degree
        if iteration > opt.feature_rest_from_iter and iteration % 1000 == 0:
            gaussians.oneupSHdegree()
            tqdm.write(f"[ITER {iteration}] Up SH Degree to {gaussians.active_sh_degree}")
            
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

        render_pkg = render_surfel(viewpoint_cam, gaussians, pipe, bg, 
                                   reflection_training=iteration > opt.refl_from_iter,
                                   normal_regularization=opt.lambda_normal > 0,)
        viewspace_point_tensor, visibility_filter, radii = render_pkg["viewspace_points"], render_pkg["visibility_filter"], render_pkg["radii"]
        image = render_pkg["render"]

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
            metal = gaussians.get_metallicity
            metal_msk_loss = metal[get_outside_msk()].mean()
            loss += refl_mask_loss_weight * metal_msk_loss

            transmission = gaussians.get_transmission
            transmission_msk_loss = transmission[get_outside_msk()].mean()
            loss += refl_mask_loss_weight * transmission_msk_loss
        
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

        # normal regularization
        if iteration > 7000 and opt.lambda_normal > 0:
            rend_normal  = render_pkg['normal_map']
            surf_normal = render_pkg['surf_normal']
            normal_error = (1 - (rend_normal * surf_normal).sum(dim=1))[None]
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
            ema_normal_for_log = 0.4 * normal_loss.item() + 0.6 * ema_normal_for_log

            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "Loss": f"{ema_loss_for_log:.{7}f}",
                    "Normal": f"{ema_normal_for_log:.{5}f}",
                    "Points": f"{len(gaussians.get_xyz)}"
                })
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # Log and save
            render_params = (pipe, background, 1.0, None, 
                             iteration > opt.refl_from_iter, False, 
                             opt.lambda_normal > 0)
            training_report(tb_writer, iteration, Ll1, loss, l1_loss, iter_start.elapsed_time(iter_end), testing_iterations, scene, render_surfel, render_params)
            if (iteration in saving_iterations):
                tqdm.write("[ITER {}] Saving Gaussians".format(iteration))
                scene.save(iteration)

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
                    tqdm.write(f"[ITER {iteration}] Densification")
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.05, scene.cameras_mean, scene.cameras_extent, size_threshold, radii)

                opacity_reset_0 = False
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    tqdm.write(f"[ITER {iteration}] Opacity Reset")
                    opacity_reset_0 = True
                    gaussians.reset_opacity()
                
                if not opt.no_normal_prop:
                    if opt.opac_lr0_interval > 0 and (iteration-500) % opt.opac_lr0_interval == 0 and (opt.refl_from_iter < iteration <= normal_prop_until_iter):
                        gaussians.set_opacity_lr(opt.opacity_lr)

                    if (iteration-500) % 1000 == 0 and (opt.refl_from_iter < iteration <= normal_prop_until_iter):
                        if not opacity_reset_0:
                            tqdm.write(f"[ITER {iteration}] Normal Propagation")
                            outside_msk = get_outside_msk()
                            opacity_old = gaussians.get_opacity
                            opac_mask = (opacity_old > 0.9).flatten()
                            if outside_msk is not None:
                                opac_mask = torch.logical_or(opac_mask, outside_msk)
                            gaussians.reset_opacity(reset_value=0.9, exclusive_msk=opac_mask)

                            refl = gaussians.get_metallicity
                            scale_mask = (refl < 0.02).flatten()
                            if outside_msk is not None:
                                scale_mask = torch.logical_or(scale_mask, outside_msk)
                            gaussians.reset_scale(enlarge_scale=1.5, exclusive_msk=scale_mask)

                            gaussians.reset_metallicity()
                            gaussians.reset_roughness()
                            
                            if opt.opac_lr0_interval > 0 and iteration != normal_prop_until_iter:
                                gaussians.set_opacity_lr(0.0)

            if not opt.no_color_prop:
                if (iteration-500) % 1000 == 0 and (opt.refl_from_iter < iteration <= color_sabotage_until_iter):
                    tqdm.write(f"[ITER {iteration}] Color Distorsion")
                    refl = gaussians.get_metallicity
                    color_mask = (refl > 0.1).flatten()                        
                    outside_msk = get_outside_msk()
                    if outside_msk is not None:
                        color_mask = torch.logical_or(color_mask, outside_msk)
                    gaussians.dist_color(exclusive_msk=color_mask)

            # Optimizer step
            if iteration < opt.iterations:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none = True)
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none = True)

            if (iteration in checkpoint_iterations):
                tqdm.write("\n[ITER {}] Saving Checkpoint".format(iteration))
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
        tb_writer = SummaryWriter(args.model_path, flush_secs=10)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer

def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene : Scene, renderFunc, renderArgs):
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
                    render_pkg = renderFunc(viewpoint, scene.gaussians, *renderArgs)
                    image = torch.clamp(render_pkg["render"], 0.0, 1.0)
                    if viewpoint.alpha_mask is not None:
                        alpha_mask = viewpoint.alpha_mask.cuda()
                        image *= alpha_mask
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), gt_image[None], global_step=iteration)
                        if "diffuse" in render_pkg:
                            diffuse = render_pkg["diffuse"]
                            tb_writer.add_images(config['name'] + "_view_{}/diffuse".format(viewpoint.image_name), diffuse, global_step=iteration)
                        if "refl_color" in render_pkg:
                            refl_color = render_pkg["refl_color"].detach()
                            tb_writer.add_images(config['name'] + "_view_{}/refl_color".format(viewpoint.image_name), refl_color, global_step=iteration)
                        if "reflectance" in render_pkg:
                            reflectance = render_pkg["reflectance"]
                            tb_writer.add_images(config['name'] + "_view_{}/reflectance".format(viewpoint.image_name), reflectance, global_step=iteration)
                        if "weights" in render_pkg:
                            weights = render_pkg["weights"]
                            tb_writer.add_images(config['name'] + "_view_{}/weights".format(viewpoint.image_name), weights, global_step=iteration)
                        if "transmission_map" in render_pkg:
                            transmission_map = render_pkg["transmission_map"]
                            tb_writer.add_images(config['name'] + "_view_{}/transmission_map".format(viewpoint.image_name), transmission_map, global_step=iteration)
                        if "metallic_map" in render_pkg:
                            metallic_map = render_pkg["metallic_map"]
                            tb_writer.add_images(config['name'] + "_view_{}/metallic_map".format(viewpoint.image_name), metallic_map, global_step=iteration)
                        if "roughness_map" in render_pkg:
                            roughness_map = render_pkg["roughness_map"]
                            tb_writer.add_images(config['name'] + "_view_{}/roughness_map".format(viewpoint.image_name), roughness_map, global_step=iteration)
                        if "inv_depth" in render_pkg and render_pkg["inv_depth"] is not None:
                            inv_depth = render_pkg["inv_depth"]
                            tb_writer.add_images(config['name'] + "_view_{}/inv_depth".format(viewpoint.image_name), inv_depth[None], global_step=iteration)
                        # if "depth_map" in render_pkg:
                        #     depth_map = render_pkg["depth_map"]
                        #     depth_map = colormap(depth_map, cmap='turbo')
                        #     tb_writer.add_images(config['name'] + "_view_{}/depth".format(viewpoint.image_name), depth_map, global_step=iteration)
                        if "alpha_map" in render_pkg:
                            alpha_map = render_pkg["alpha_map"]
                            tb_writer.add_images(config['name'] + "_view_{}/alpha".format(viewpoint.image_name), alpha_map, global_step=iteration)
                        if "normal_map" in render_pkg:
                            normal_map = render_pkg["normal_map"]
                            normal_map = (normal_map + 1.0) / 2.0
                            tb_writer.add_images(config['name'] + "_view_{}/normal".format(viewpoint.image_name), normal_map, global_step=iteration)
                        if "surf_normal" in render_pkg:
                            surf_normal = render_pkg["surf_normal"]
                            surf_normal = (surf_normal + 1.0) / 2.0
                            tb_writer.add_images(config['name'] + "_view_{}/surf_normal".format(viewpoint.image_name), surf_normal, global_step=iteration)
                    
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                tqdm.write("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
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

    parser.add_argument("--config", type=str, default=None)

    # Load YAML defaults
    load_yaml_config(parser)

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
