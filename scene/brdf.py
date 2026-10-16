import os

import numpy as np
import torch
import nvdiffrast.torch as dr

def saturate_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(dim=-1, keepdim=True).clamp(min=1e-4, max=1.0)

def get_brdf_lut() -> torch.Tensor:
    brdf_lut_path = os.path.join(os.path.dirname(__file__), "brdf_256_256.bin")
    brdf_lut = torch.from_numpy(
        np.fromfile(brdf_lut_path, dtype=np.float32).reshape(1, 256, 256, 2)
    )
    return brdf_lut

def get_brdf_reflectance(brdf_lut: torch.Tensor, view_dirs: torch.Tensor, base_color: torch.Tensor, specular: torch.Tensor, roughness: torch.Tensor, normal_map: torch.Tensor) -> torch.Tensor:
    """
    Get the BRDF reflectance for a given roughness and NoV (cosine of the angle between normal and view direction).
    Args:
        roughness: A tensor of shape [H, W] representing the roughness values.
        NoV: A tensor of shape [H, W] representing the cosine of the angle between normal and view direction.
        brdf_lut: A tensor of shape [1, 256, 256, 2] representing the precomputed BRDF lookup table.
    Returns:
        A tensor of shape [H, W] representing the BRDF reflectance.
    """
    rough_map = roughness.permute(1, 2, 0)  # [H, W, 1]
    rough_map = rough_map.unsqueeze(0)  # [1, H, W, 1]
    n_map = normal_map.unsqueeze(0)  # [1, H, W, 3]
    rays_d = view_dirs.unsqueeze(0)  # [1, H, W, 3]

    NoV = saturate_dot(n_map, rays_d)  # [H, W, 1]
    fg_uv = torch.cat((NoV, rough_map), dim=-1)  # [H, W, 2]
    fg_lookup = dr.texture(
        brdf_lut,  # [1, 256, 256, 2]
        fg_uv.contiguous(),  # [H, W, 2]
        filter_mode="linear",
        boundary_mode="clamp",
    )  # [H, W, 2]
    fg_lookup = fg_lookup.squeeze(0)  # [H, W, 2]
    
    F0 = (1.0 - specular) * 0.04 + base_color * specular
    F0 = F0.permute(1, 2, 0)  # [H, W, 3]
    return F0 * fg_lookup[..., 0:1] + fg_lookup[..., 1:2]