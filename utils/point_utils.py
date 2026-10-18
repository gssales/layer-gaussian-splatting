import torch

def depths_to_points(view, depthmap):
    rays_d = view.get_camera_rays(scale_intrinsics=True)  # [H, W, 3]

    # Camera origin in world coordinates
    R = view.R.T
    T = view.T
    rays_o = -R.T @ T  # [3]
    
    # [K, 1, H, W] -> [K, H, W, 1]
    depth = depthmap.permute(0, 2, 3, 1)

    # [K, H, W, 3]
    points = rays_o[None, None, None, :] + depth * rays_d[None, :, :, :]

    return points

def depth_to_normal(view, depth):
    """
        view: view camera
        depth: depthmap 
    """
    points = depths_to_points(view, depth)

    dx = points[:, 2:, 1:-1, :] - points[:, :-2, 1:-1, :]
    dy = points[:, 1:-1, 2:, :] - points[:, 1:-1, :-2, :]

    normals = torch.nn.functional.normalize(torch.cross(dx, dy, dim=-1), dim=-1)

    # Leave border normals zero
    output = torch.zeros_like(points)
    output[:, 1:-1, 1:-1, :] = normals

    return output.permute(0, 3, 1, 2)
