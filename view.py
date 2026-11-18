from scene import Scene, GaussianModel
from argparse import ArgumentParser
from arguments import ModelParams, OptimizationParams, PipelineParams, get_combined_args
from gaussian_renderer import render, network_gui
from utils.general_utils import inverse_sigmoid
from utils.image_utils import render_net_image
import torch

def view(dataset, pipe, opt, iteration, checkpoint=None):
    
    view_render_options = ['Render', 'Base Layers', 'Alpha', 'SH Alpha', 'Attenuation', 'Normal', 'Depth']
    max_layers = 2

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False, skip_images=True)
    opacity_attn = gaussians.get_opacity_attenuation
    print(f"\n[ITER {iteration}] Opacity attenuation stats: min {opacity_attn.min().item():.4f}, max {opacity_attn.max().item():.4f}, mean {opacity_attn.mean().item():.4f}")

    N = 500
    with torch.no_grad():
        opacity_attn = gaussians.get_opacity_attenuation  # [P, 15, 1]

        # Compute one magnitude score per Gaussian
        scores = torch.linalg.vector_norm(opacity_attn.flatten(1), dim=1)  # [P]

        # Select N Gaussians with the largest scores
        # N = min(N, scores.numel())
        top_scores, top_indices = torch.topk(scores, k=N, largest=True)

        # Optional: boolean mask [P]
        top_mask = torch.zeros_like(scores, dtype=torch.bool)
        top_mask[top_indices] = True

        orig_opacity = gaussians._opacity.clone()

    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    print("Network Started, waiting for connection...")
    while True:
        with torch.no_grad():
            if network_gui.conn == None:
                network_gui.try_connect(view_render_options, max_layers)
            while network_gui.conn != None:
                try:
                    net_image_bytes = None
                    custom_cam, _, _, scaling_modifer, render_mode, layer = network_gui.receive_monitor()
                    if scaling_modifer is not None and scaling_modifer < 0.5:
                        opacity = gaussians._opacity
                        scale = torch.tensor(
                            min(scaling_modifer, 0.999),
                            device=opacity.device,
                            dtype=opacity.dtype
                        )
                        opacity[~top_mask] = -10
                        opacity[top_mask] = orig_opacity[top_mask]
                    else:
                        opacity = orig_opacity
                    
                    if custom_cam != None:
                        render_pkg = render(custom_cam, gaussians, pipe, background, 1.0, reflection_training=False, normal_regularization=True)
                        net_image = render_net_image(render_pkg, view_render_options, render_mode, max_layers, layer)
                        net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                    metrics_dict = {
                        "#": gaussians.get_opacity.shape[0],
                        "it": iteration
                        # Add more metrics as needed
                    }
                    network_gui.send(net_image_bytes, dataset.source_path, metrics_dict)
                except Exception as e:
                    raise e
                    print('Viewer closed')
                    exit(0)

if __name__ == "__main__":

    # Set up command line argument parser
    parser = ArgumentParser(description="Exporting script parameters")
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    opt = OptimizationParams(parser)
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--iteration', type=int, default=30000)
    parser.add_argument("--start_checkpoint", type=str, default = None)
    args = get_combined_args(parser)
    print("View: " + args.model_path)
    network_gui.init(args.ip, args.port)
    
    view(lp.extract(args), pp.extract(args), opt.extract(args), args.iteration)

    print("\nViewer closed.")