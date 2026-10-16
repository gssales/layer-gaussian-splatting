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
from scene import Scene
import os
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import colormap, plot_colormap, safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel
try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False


def render_set(model_path, name, iteration, views, gaussians, pipeline, background, train_test_exp, separate_sh):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")
    depth_path = os.path.join(model_path, name, "ours_{}".format(iteration), "depth")
    density_path = os.path.join(model_path, name, "ours_{}".format(iteration), "density")
    normal_path = os.path.join(model_path, name, "ours_{}".format(iteration), "normal")
    surf_normal_path = os.path.join(model_path, name, "ours_{}".format(iteration), "surf_normal")
    alpha_path = os.path.join(model_path, name, "ours_{}".format(iteration), "alpha_map")
    specular_map_path = os.path.join(model_path, name, "ours_{}".format(iteration), "specular_map")
    roughness_map_path = os.path.join(model_path, name, "ours_{}".format(iteration), "roughness_map")
    refl_color_path = os.path.join(model_path, name, "ours_{}".format(iteration), "refl_color")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    makedirs(depth_path, exist_ok=True)
    makedirs(density_path, exist_ok=True)
    makedirs(normal_path, exist_ok=True)
    makedirs(surf_normal_path, exist_ok=True)
    makedirs(alpha_path, exist_ok=True)
    makedirs(specular_map_path, exist_ok=True)
    makedirs(roughness_map_path, exist_ok=True)
    makedirs(refl_color_path, exist_ok=True)

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        render_pkg = render(view, gaussians, pipeline, background, use_trained_exp=train_test_exp, separate_sh=separate_sh, reflection_training=True)
        rendering = render_pkg['render']
        gt = view.original_image[0:3, :, :]

        if args.train_test_exp:
            rendering = rendering[..., rendering.shape[-1] // 2:]
            gt = gt[..., gt.shape[-1] // 2:]

        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))

        layers = render_pkg["render_layers"]
        depth_stats = render_pkg["depth_stats"]
        depth = render_pkg["depth"]
        gaussian_density = render_pkg["gaussian_density"]
        normal_map = render_pkg["normal_map"]
        surf_normal = render_pkg["surf_normal"]
        alpha_map = render_pkg["alpha_map"]
        specular_map = render_pkg["specular_map"]
        roughness_map = render_pkg["roughness_map"]
        refl_color = render_pkg["refl_color"]

        torchvision.utils.save_image(layers, os.path.join(render_path, '{0:05d}_layers'.format(idx) + ".png"))

        torchvision.utils.save_image(specular_map, os.path.join(specular_map_path, '{0:05d}_specular_map'.format(idx) + ".png"))
        torchvision.utils.save_image(roughness_map, os.path.join(roughness_map_path, '{0:05d}_roughness_map'.format(idx) + ".png"))
        torchvision.utils.save_image(refl_color, os.path.join(refl_color_path, '{0:05d}_refl_color'.format(idx) + ".png"))

        mean_depth = depth_stats[..., 0]
        # mean_depth = (mean_depth - mean_depth.min()) / (mean_depth.max() - mean_depth.min())
        mean_depth = plot_colormap(mean_depth.cpu().numpy(), cmap='turbo', vmax=None)
        max_depth = depth_stats[..., 1]
        # max_depth = (max_depth - max_depth.min()) / (max_depth.max() - max_depth.min())
        max_depth = plot_colormap(max_depth.cpu().numpy(), cmap='turbo', vmax=None)
        torchvision.utils.save_image(mean_depth, os.path.join(depth_path, '{0:05d}_avg_depth_between'.format(idx) + ".png"))
        torchvision.utils.save_image(max_depth, os.path.join(depth_path, '{0:05d}_max_depth_between'.format(idx) + ".png"))
        depth_img = depth.permute(0, 2, 3, 1).sum(dim=0)
        depth_img = colormap(depth_img, cmap='turbo')
        torchvision.utils.save_image(depth_img, os.path.join(depth_path,  '{0:05d}_depth'.format(idx) + ".png"))

        gaussian_density_img = gaussian_density.permute(1, 2, 0)
        gaussian_density_img = plot_colormap(gaussian_density_img.cpu().numpy(), cmap='turbo', vmax=None)
        torchvision.utils.save_image(gaussian_density_img, os.path.join(density_path, '{0:05d}_gaussian_density'.format(idx) + ".png"))

        # normal_map = normal_map.permute(1, 2, 0)
        normal_map = (normal_map + 1.0) / 2.0
        torchvision.utils.save_image(normal_map, os.path.join(normal_path, '{0:05d}_normal_map'.format(idx) + ".png"))

        surf_normal = (surf_normal + 1.0) / 2.0
        torchvision.utils.save_image(surf_normal, os.path.join(surf_normal_path, '{0:05d}_surf_normal'.format(idx) + ".png"))

        torchvision.utils.save_image(alpha_map, os.path.join(alpha_path, '{0:05d}_alpha_map'.format(idx) + ".png"))

def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, separate_sh: bool):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
             render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, dataset.train_test_exp, separate_sh)

        if not skip_test:
             render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background, dataset.train_test_exp, separate_sh)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, SPARSE_ADAM_AVAILABLE)