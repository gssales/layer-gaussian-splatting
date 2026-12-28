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

from matplotlib import pyplot as plt
import torch

def mse(img1, img2):
    return (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)

def psnr(img1, img2):
    mse = (((img1 - img2)) ** 2).view(img1.shape[0], -1).mean(1, keepdim=True)
    return 20 * torch.log10(1.0 / torch.sqrt(mse))

def colormap(map, cmap="turbo"):
    colors = torch.tensor(plt.cm.get_cmap(cmap).colors).to(map.device)
    map = (map - map.min()) / (map.max() - map.min())
    map = (map * 255).round().long().squeeze()
    map = colors[map].permute(2,0,1)
    return map

def render_net_image_surfel(render_pkg, render_items, render_mode, max_layers, layer):
    if render_mode >= len(render_items):
        render_mode = 0  
    output = render_items[render_mode].lower()
    if output == 'alpha':
        net_image = render_pkg["alpha_map"]
    elif output == 'normal':
        net_image = render_pkg["normal_map"]
        net_image = (net_image+1)/2
    elif output == 'depth':
        net_image = render_pkg["inv_depth"]
        # net_image = net_image/net_image.max()
    elif output == 'base layers':
        net_image = render_pkg["render_layers"]
    else:
        return render_pkg["render"]

    if layer < 0:
        layer_weights = render_pkg["layer_weights"]
        net_image = (net_image*layer_weights).sum(0)
    else:
        l = min(layer, max_layers)
        net_image = net_image[l]

    if net_image.shape[0]==1:
        net_image = net_image.repeat(3,1,1)
        # net_image = colormap(net_image)
    return net_image

def render_net_image(render_pkg, render_items, render_mode, max_layers, layer):
    if render_mode >= len(render_items):
        render_mode = 0
    output = render_items[render_mode].lower()
    use_sh_alpha = False
    if output == 'alpha':
        net_image = render_pkg["alpha_map"]
    elif output == 'sh alpha':
        net_image = render_pkg["image_alpha"]
        use_sh_alpha = True
    elif output == 'attenuation':
        net_image = render_pkg["attenuation_map"]
        use_sh_alpha = True
    elif output == 'normal':
        net_image = render_pkg["normal_map"]
        net_image = (net_image+1)/2
    elif output == 'depth':
        net_image = render_pkg["depth"]
        net_image = net_image/net_image.max()
    elif output == 'base layers':
        net_image = render_pkg["render_layers"]
        use_sh_alpha = True
    else:
        return render_pkg["render"]

    if layer < 0:
        alpha = render_pkg["alpha_map"]
        if use_sh_alpha:
            alpha = render_pkg["image_alpha"]

        # Compute accumulated transparency of layers in front
        transparency = 1.0 - alpha
        weights = torch.cumprod(
            transparency.flip(0), dim=0
        ).flip(0)
    
        # Shift weights to exclude each layer's own transparency
        weights = torch.cat([
            weights[1:],
            torch.ones_like(weights[:1])
        ], dim=0)

        net_image = (net_image*weights).sum(0)
    else:
        l = min(layer, max_layers)
        net_image = net_image[l]

    if net_image.shape[0]==1:
        net_image = net_image.repeat(3,1,1)
        # net_image = colormap(net_image)
    return net_image