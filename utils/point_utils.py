import torch
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os, cv2
import matplotlib.pyplot as plt
import math

def depths_to_points(view, depthmap):
    c2w = (view.world_view_transform.T).inverse()
    W, H = view.image_width, view.image_height
    ndc2pix = torch.tensor([
        [W / 2, 0, 0, (W) / 2],
        [0, H / 2, 0, (H) / 2],
        [0, 0, 0, 1]]).float().cuda().T
    projection_matrix = c2w.T @ view.full_proj_transform
    intrins = (projection_matrix @ ndc2pix)[:3,:3].T
    
    grid_x, grid_y = torch.meshgrid(torch.arange(W, device='cuda').float(), torch.arange(H, device='cuda').float(), indexing='xy')
    points = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1)
    rays_d = points @ intrins.inverse().T @ c2w[:3,:3].T
    rays_o = c2w[:3,3]
    depth = depthmap.permute(0, 2, 3, 1)
    points = depth * rays_d[None, :, :, :] + rays_o[None, None, None, :]
    return points

def depth_to_normal(view, depth):
    """
        view: view camera
        depth: depthmap 
    """
    points = depths_to_points(view, depth)
    output = torch.zeros_like(points)
    dx = torch.cat([points[:, 2:, 1:-1, :] - points[:, :-2, 1:-1, :]], dim=0)
    dy = torch.cat([points[:, 1:-1, 2:, :] - points[:, 1:-1, :-2, :]], dim=1)
    normal_map = torch.nn.functional.normalize(torch.cross(dx, dy, dim=-1), dim=-1)
    output[:, 1:-1, 1:-1, :] = normal_map
    return output.permute(0, 3, 1, 2)

# def depths_to_points(view, depthmap):
#     rays_d = view.get_camera_rays()  # [H, W, 3]

#     # Camera origin in world coordinates
#     R = view.R.T
#     T = view.T
#     rays_o = -R.T @ T  # [3]
    
#     # [K, 1, H, W] -> [K, H, W, 1]
#     depth = depthmap.permute(0, 2, 3, 1)

#     # [K, H, W, 3]
#     points = rays_o[None, None, None, :] + depth * rays_d[None, :, :, :]

#     return points

# def depth_to_normal(view, depth):
#     """
#         view: view camera
#         depth: depthmap 
#     """
#     points = depths_to_points(view, depth)

#     dx = points[:, 2:, 1:-1, :] - points[:, :-2, 1:-1, :]
#     dy = points[:, 1:-1, 2:, :] - points[:, 1:-1, :-2, :]

#     normals = torch.nn.functional.normalize(torch.cross(dx, dy, dim=-1), dim=-1)

#     # Leave border normals zero
#     output = torch.zeros_like(points)
#     output[:, 1:-1, 1:-1, :] = normals

#     return output.permute(0, 3, 1, 2)
