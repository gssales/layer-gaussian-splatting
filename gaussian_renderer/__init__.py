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
from torch.nn import functional as F
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings as GSRasterSettings, GaussianRasterizer as GSRasterizer
from diff_surfel_rasterization_depth import GaussianRasterizationSettings as SurfelDepthRasterizationSettings, GaussianRasterizer as SurfelDepthRasterizer
from diff_layer_surfel_rasterization import GaussianRasterizationSettings as SurfelRasterizationSettings, GaussianRasterizer as SurfelRasterizer
from diff_layer_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.brdf import get_brdf_reflectance, get_material_weights, get_material_weights_view_consistent
from scene.cameras import Camera
from scene.gaussian_model import GaussianModel
from scene.gaussian_surfel_model import GaussianSurfelModel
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
           scaling_modifier = 1.0, override_color = None, 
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

    # Create Pruning Score gradient
    scores = torch.zeros_like(pc._opacity, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        scores.retain_grad()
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
    rendered_image, radii, depth_stats, out_ts = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        opacity_attenuation_shs = opacity_attenuation_shs,
        input_ts = input_data,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp,
        scores = scores)

    inv_depth = None
    if viewpoint_camera.depth_reliable:
        inv_depth = render_invdepth(viewpoint_camera, pc, pipe, bg_color)
        
    # Apply exposure to rendered image (training only)
    if use_trained_exp:
        exposure = pc.get_exposure_from_name(viewpoint_camera.image_name)
        rendered_image = torch.matmul(rendered_image.permute(1, 2, 0), exposure[:3, :3]).permute(2, 0, 1) + exposure[:3, 3,   None, None]

    rgb = rendered_image[:, :3]       # [K, 3, W, H]
    image_alpha = rendered_image[:, 3:4]    # [K, 1, W, H]

    # Compute accumulated transparency of layers in front
    transparency = 1.0 - image_alpha
    weights = torch.cumprod(
        transparency.flip(0), dim=0
    ).flip(0)

    # Shift weights to exclude each layer's own transparency
    weights = torch.cat([
        weights[1:],
        torch.ones_like(weights[:1])
    ], dim=0)

    gaussian_density = depth_stats[2, :, :].unsqueeze(0)
    depth_stats = depth_stats[:2, :, :]
    
    depth_map = out_ts[:,0:1]
    alpha_map = out_ts[:,1:2] # [K,1,H,W]
    normal_map = out_ts[:,2:5]
    specular_map = out_ts[:,5:6]
    roughness_map = out_ts[:,6:7]
    env_scope_mask = out_ts[:,7:8]
    attenuation_map = out_ts[:,8:9] # [K,1,H,W]

    if reflection_training:
        normalized_normal_map = (normal_map.permute(0,2,3,1) / torch.norm(normal_map.permute(0,2,3,1), dim=-1, keepdim=True).clamp(min=1e-6)).permute(0,3,1,2)

        r_map = torch.zeros_like(roughness_map)
        refl_color = get_refl_color(pc.get_envmap, viewpoint_camera, normalized_normal_map, r_map)

        if use_brdf:
            reflectance = get_brdf_reflectance(pc.get_brdf_lut, viewpoint_camera.get_camera_rays(), rgb, specular_map, roughness_map, normalized_normal_map.detach())
        else:
            reflectance = torch.ones_like(specular_map)

        final_image_layers = rgb * (1 - specular_map) + refl_color * specular_map * reflectance
        final_image = (final_image_layers * weights).sum(0)
    else:
        refl_color = torch.zeros_like(rgb)
        final_image = (rgb * weights).sum(0)

    surf_normal = torch.zeros_like(normal_map)
    if normal_regularization:
        render_depth = depth_map / alpha_map.clamp(min=1e-3, max=1.0)
        render_depth = torch.nan_to_num(render_depth, 0, 0)
        surf_normal = depth_to_normal(viewpoint_camera, render_depth)
        surf_normal = surf_normal * (alpha_map).detach()

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    out = {
        "render": final_image,
        "render_layers": rgb,
        "inv_depth": inv_depth,
        "specular_map" : specular_map,
        "roughness_map" : roughness_map,
        "refl_color" : refl_color,
        "viewspace_points": screenspace_points,
        "scores": scores,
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

def render_surfel(viewpoint_camera: Camera, pc : GaussianSurfelModel, pipe, bg_color : torch.Tensor, 
                  scaling_modifier = 1.0, override_color = None, 
                  use_trained_exp=False, reflection_training=False, use_brdf=False, 
                  normal_regularization=False): 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = SurfelRasterizationSettings(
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
        # antialiasing=pipe.antialiasing
    )

    rasterizer = SurfelRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None

    if pipe.compute_cov3D_python:
        splat2world = pc.get_covariance(scaling_modifier)
        W, H = viewpoint_camera.image_width, viewpoint_camera.image_height
        near, far = viewpoint_camera.znear, viewpoint_camera.zfar
        ndc2pix = torch.tensor([
            [W / 2, 0, 0, (W-1) / 2],
            [0, H / 2, 0, (H-1) / 2],
            [0, 0, far-near, near],
            [0, 0, 0, 1]]).float().cuda().T
        world2pix =  viewpoint_camera.full_proj_transform @ ndc2pix
        cov3D_precomp = (splat2world[:, [0,1,3]] @ world2pix[:,[0,1,3]]).permute(0,2,1).reshape(-1, 9) # column major
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    pipe.convert_SHs_python = False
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
            shs = pc.get_features
    else:
        colors_precomp = override_color

    normals = pc.get_normals(viewpoint_camera.camera_center)
    view_dir = F.normalize(
        viewpoint_camera.camera_center[None] - pc.get_xyz,
        dim=-1
    )

    base_colors = pc.get_features_dc.squeeze(1)
    metallicity = pc.get_metallicity
    roughness = pc.get_roughness
    transmission = pc.get_transmission
    input_data = torch.cat([metallicity, roughness, transmission], dim=1)

    if reflection_training:
        w_r, w_d, w_t = get_material_weights_view_consistent(
            normals, view_dir, roughness,
            metallicity, transmission,
            base_colors, pc.get_brdf_lut
        )
    else:
        w_r = torch.zeros_like(base_colors)
        w_d = torch.ones_like(transmission)
        w_t = torch.zeros_like(transmission)

    material_weights = torch.cat([w_r, w_d, w_t], dim=1).contiguous()

    # Rasterize visible Gaussians to image, obtain their radii (on screen).
    rendered_image, output_ts, extra_ts, radii = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        input_ts = input_data,
        opacities = opacity,
        materials = material_weights,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp)
    
    inv_depth = None
    if viewpoint_camera.depth_reliable:
        inv_depth = render_surfel_invdepth(viewpoint_camera, pc, pipe, bg_color)

    rgb = rendered_image             # [K, 3, H, W]

    depth_map = extra_ts[:, 0:1]
    alpha_map = extra_ts[:, 1:2]      # Optical alpha
    normal_map = extra_ts[:, 2:5]
    reflectance = extra_ts[:, 5:8]
    diffuse = extra_ts[:, 8:11]
    geom_weights = extra_ts[:, 11:12]

    metallic_map = output_ts[:, 0:1]
    roughness_map = output_ts[:, 1:2]
    transmission_map = output_ts[:, 2:3]

    transparency = 1.0 - alpha_map
    layer_weights = torch.cumprod(
        transparency.flip(0), dim=0
    ).flip(0)
    layer_weights = torch.cat([
        layer_weights[1:],
        torch.ones_like(layer_weights[:1])
    ], dim=0)
    
    # Convert camera-space normals to world space
    V = viewpoint_camera.world_view_transform[:3, :3]
    normal_map = (
        normal_map.permute(0, 2, 3, 1) @ V.T
    ).permute(0, 3, 1, 2)

    # Normalize normals independently for each layer
    normal_map = F.normalize(normal_map, dim=1, eps=1e-6)

    if reflection_training:
        r_map = torch.zeros_like(roughness_map)
        refl_color = get_refl_color(
            pc.get_envmap,
            viewpoint_camera,
            normal_map,
            r_map
        )

        final_image_layers = diffuse + reflectance * refl_color
    else:
        refl_color = torch.zeros_like(rgb)
        final_image_layers = diffuse

    # Compose layers
    final_image = (final_image_layers * layer_weights).sum(dim=0)
    # Add remaining background contribution
    final_image = final_image + (
        transparency.prod(dim=0) * bg_color[:, None, None]
    )

    surf_normal = torch.zeros_like(normal_map)
    if normal_regularization:
        render_depth = depth_map / geom_weights.clamp_min(1e-6)
        render_depth = torch.nan_to_num(render_depth, nan=0.0, posinf=0.0, neginf=0.0)
        surf_normal = depth_to_normal(viewpoint_camera, render_depth)
        surf_normal = surf_normal * geom_weights.detach()

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    out = {
        "render": final_image,
        "render_layers": final_image_layers,
        "layer_weights": layer_weights,
        "viewspace_points": screenspace_points,
        "visibility_filter" : (radii > 0).nonzero(),
        "radii": radii,
        "inv_depth": inv_depth,
        "depth_map": depth_map,
        "alpha_map": alpha_map,
        "normal_map": normal_map,
        "surf_normal": surf_normal,
        "metallic_map": metallic_map,
        "roughness_map": roughness_map,
        "transmission_map": transmission_map,
        "diffuse": diffuse,
        "reflectance": reflectance,
        "weights": geom_weights,
        "refl_color": refl_color
    }
    
    return out

def render_surfel_invdepth(viewpoint_camera, pc : GaussianSurfelModel, pipe, bg_color : torch.Tensor):
    
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = SurfelDepthRasterizationSettings(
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
        # antialiasing=pipe.antialiasing
    )
    
    rasterizer = SurfelDepthRasterizer(raster_settings=raster_settings)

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
