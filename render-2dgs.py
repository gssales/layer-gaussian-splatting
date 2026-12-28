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
from gaussian_renderer import render, render_surfel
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


def render_set(model_path, name, iteration, views, gaussians, pipeline, background, refl):
    render_path = os.path.join(model_path, name, "ours_{}".format(iteration), "renders")
    gts_path = os.path.join(model_path, name, "ours_{}".format(iteration), "gt")
    others_path = os.path.join(model_path, name, "ours_{}".format(iteration), "others")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    makedirs(others_path, exist_ok=True)

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        render_pkg = render_surfel(view, gaussians, pipeline, background, reflection_training=refl)
        rendering = render_pkg['render']
        gt = view.original_image[0:3, :, :]

        if args.train_test_exp:
            rendering = rendering[..., rendering.shape[-1] // 2:]
            gt = gt[..., gt.shape[-1] // 2:]

        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))

        layers = render_pkg["render_layers"]
        normal_map = render_pkg["normal_map"]
        surf_normal = render_pkg["surf_normal"]
        alpha_map = render_pkg["alpha_map"]
        metallic_map = render_pkg["metallic_map"]
        roughness_map = render_pkg["roughness_map"]
        transmission_map = render_pkg["transmission_map"]
        refl_color = render_pkg["refl_color"]

        torchvision.utils.save_image(layers, os.path.join(render_path, '{0:05d}_layers'.format(idx) + ".png"))

        torchvision.utils.save_image(metallic_map, os.path.join(others_path, '{0:05d}_metallic'.format(idx) + ".png"))
        torchvision.utils.save_image(roughness_map, os.path.join(others_path, '{0:05d}_roughness'.format(idx) + ".png"))
        torchvision.utils.save_image(transmission_map, os.path.join(others_path, '{0:05d}_transmission'.format(idx) + ".png"))
        torchvision.utils.save_image(refl_color, os.path.join(others_path, '{0:05d}_refl_color'.format(idx) + ".png"))

        # normal_map = normal_map.permute(1, 2, 0)
        normal_map = (normal_map + 1.0) / 2.0
        torchvision.utils.save_image(normal_map, os.path.join(others_path, '{0:05d}_normal'.format(idx) + ".png"))

        surf_normal = (surf_normal + 1.0) / 2.0
        torchvision.utils.save_image(surf_normal, os.path.join(others_path, '{0:05d}_surf_normal'.format(idx) + ".png"))

        torchvision.utils.save_image(alpha_map, os.path.join(others_path, '{0:05d}_alpha'.format(idx) + ".png"))

def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, refl: bool):
    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree)
        scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if not skip_train:
             render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), gaussians, pipeline, background, refl)

        if not skip_test:
             render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), gaussians, pipeline, background, refl)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--refl", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    render_sets(model.extract(args), args.iteration, pipeline.extract(args), args.skip_train, args.skip_test, args.refl)