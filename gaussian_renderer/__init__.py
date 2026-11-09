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
from diff_gaussian_rasterization import GaussianRasterizationSettings as GSRasterSettings, GaussianRasterizer as GSRasterizer
from diff_layer_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.brdf import get_brdf_reflectance
from scene.cameras import Camera
from scene.gaussian_model import GaussianModel
from utils.point_utils import depth_to_normal
from utils.sh_utils import eval_sh

def reflection(rayd, normal):
    refl = rayd - 2*normal*torch.sum(rayd*normal, dim=-1, keepdim=True)
    return refl

def get_refl_color2(envmap: torch.Tensor, cam: Camera, normal_map, roughness_map):
    rays_d = cam.get_camera_rays()
    rays_d = reflection(rays_d, normal_map)
    H,W = rays_d.shape[1:3]
    outcolor = torch.sigmoid(envmap(rays_d.reshape(-1,3)))
    outcolor = outcolor.reshape(H,W,3).permute(2,0,1)
    return outcolor

def get_refl_color(envmap: torch.Tensor, cam: Camera, normal_map, roughness_map):
    normal_map = normal_map.permute(0,2,3,1)
    roughness_map = roughness_map.permute(0,2,3,1)
    rays_d = cam.get_camera_rays()
    rays_d = reflection(rays_d, normal_map)
    return torch.sigmoid(envmap(rays_d, roughness_map.squeeze(-1).contiguous()))

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, 
           scaling_modifier = 1.0, separate_sh = False, override_color = None, 
           use_trained_exp=False, reflection_training=False, use_brdf=False, 
           normal_regularization=False, scope_mask=None):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        opac_sh_degree=pc.active_sh_opac_attenuation_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        antialiasing=pipe.antialiasing
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None

    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            if separate_sh:
                dc, shs = pc.get_features_dc, pc.get_features_rest
            else:
                shs = pc.get_features
    else:
        colors_precomp = override_color

    opacity_attenuation_shs = pc.get_opacity_attenuation

    if scope_mask is not None:
        _scope_mask = ~scope_mask.unsqueeze(1)
    else:
        _scope_mask = torch.ones_like(pc.get_opacity, device="cuda") == 1.0

    depth = pc.get_depths(viewpoint_camera)
    alpha = torch.ones_like(opacity)
    normal = pc.get_min_axis(viewpoint_camera.camera_center)
    specular = pc.get_specular
    roughness = pc.get_roughness
    input_data = torch.cat([depth, alpha, normal, specular, roughness, _scope_mask, torch.zeros_like(opacity)], dim=1)

    # Rasterize visible Gaussians to image, obtain their radii (on screen). 
    if separate_sh:
        rendered_image, radii, _ = rasterizer(
            means3D = means3D,
            means2D = means2D,
            dc = dc,
            shs = shs,
            colors_precomp = colors_precomp,
            opacities = opacity,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = cov3D_precomp)
    else:
        rendered_image, radii, _, depth_stats, out_ts = rasterizer(
            means3D = means3D,
            means2D = means2D,
            shs = shs,
            colors_precomp = colors_precomp,
            opacities = opacity,
            opacity_attenuation_shs = opacity_attenuation_shs,
            input_ts = input_data,
            scales = scales,
            rotations = rotations,
            cov3D_precomp = cov3D_precomp)

    inv_depth = None
    if viewpoint_camera.depth_reliable:
        inv_depth = render_invdepth(viewpoint_camera, pc, pipe, bg_color)
        
    # Apply exposure to rendered image (training only)
    if use_trained_exp:
        exposure = pc.get_exposure_from_name(viewpoint_camera.image_name)
        rendered_image = torch.matmul(rendered_image.permute(1, 2, 0), exposure[:3, :3]).permute(2, 0, 1) + exposure[:3, 3,   None, None]

    gaussian_density = depth_stats[2, :, :].unsqueeze(0)
    depth_stats = depth_stats[:2, :, :]
    
    depth_map = out_ts[:,0:1]
    alpha_map = out_ts[:,1:2] # [K,1,H,W]
    normal_map = out_ts[:,2:5]
    specular_map = out_ts[:,5:6]
    roughness_map = out_ts[:,6:7]
    env_scope_mask = out_ts[:,7:8]
    attenuation_map = -out_ts[:,8:9] # [K,1,H,W]

    image_alpha = rendered_image[:,3:4, :, :]
    image_alpha_compose = 1 - image_alpha[1]
    rendered_image = rendered_image[:,:3, :, :]

    alpha_compose = 1 - alpha_map[1]
    if reflection_training:
        normalized_normal_map = (normal_map.permute(0,2,3,1) / torch.norm(normal_map.permute(0,2,3,1), dim=-1, keepdim=True).clamp(min=1e-6)).permute(0,3,1,2)

        r_map = torch.zeros_like(roughness_map)
        refl_color = get_refl_color(pc.get_envmap, viewpoint_camera, normalized_normal_map, r_map)

        if use_brdf:
            reflectance = get_brdf_reflectance(pc.get_brdf_lut, viewpoint_camera.get_camera_rays(), rendered_image, specular_map, roughness_map, normalized_normal_map.detach())
        else:
            reflectance = torch.ones_like(specular_map)

        final_image_layers = rendered_image * (1 - specular_map) + refl_color * specular_map * reflectance
        final_image = final_image_layers[0] * image_alpha_compose + final_image_layers[1]
    else:
        refl_color = torch.zeros_like(rendered_image)
        final_image = rendered_image[0] * image_alpha_compose + rendered_image[1]

    surf_normal = torch.zeros_like(normal_map)
    if normal_regularization:
        render_depth = depth_map / alpha_map.clamp(min=1e-3, max=1.0)
        render_depth = torch.nan_to_num(render_depth, 0, 0)
        surf_normal = depth_to_normal(viewpoint_camera, render_depth)
        surf_normal = surf_normal * (alpha_map).detach()

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    rendered_image = rendered_image.clamp(0, 1)
    out = {
        "render": final_image,
        "render_layers": rendered_image,
        "inv_depth": inv_depth,
        "specular_map" : specular_map,
        "roughness_map" : roughness_map,
        "refl_color" : refl_color,
        "viewspace_points": screenspace_points,
        "visibility_filter" : (radii > 0).nonzero(),
        "radii": radii,
        "depth" : depth_map,
        "depth_stats" : depth_stats.permute(1, 2, 0),
        "gaussian_density" : gaussian_density,
        "normal_map" : normal_map,
        "surf_normal" : surf_normal,
        "alpha_map" : alpha_map,
        "image_alpha" : image_alpha,
        "env_scope_mask" : env_scope_mask,
        "attenuation_map" : attenuation_map,
        }
    
    return out

def render_invdepth(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor):
    
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GSRasterSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=1.0,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        antialiasing=pipe.antialiasing
    )
    
    rasterizer = GSRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    shs = pc.get_features
    opacity = pc.get_opacity
    scales = pc.get_scaling
    rotations = pc.get_rotation
    
    _, _, inv_depth = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = None,
        opacities = torch.ones_like(opacity),
        scales = scales,
        rotations = rotations,
        cov3D_precomp = None)

    return inv_depth