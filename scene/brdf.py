import os

import numpy as np
import torch
import nvdiffrast.torch as dr
from torch.nn import functional as F

def saturate_dot(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a * b).sum(dim=-1, keepdim=True).clamp(min=1e-4, max=1.0)

def get_brdf_lut() -> torch.Tensor:
    brdf_lut_path = os.path.join(os.path.dirname(__file__), "brdf_256_256.bin")
    brdf_lut = torch.from_numpy(
        np.fromfile(brdf_lut_path, dtype=np.float32).reshape(1, 256, 256, 2)
    )
    return brdf_lut

def get_material_weights(
    normal,
    view_dir,
    roughness,
    metallicity,
    transmission,
    base_color,
    brdf_lut
):
    # normal:       [P, 3]
    # view_dir:     [P, 3]
    # roughness:    [P, 1]
    # metallicity:  [P, 1]
    # transmission: [P, 1]
    # base_color:   [P, 3]

    normal = F.normalize(normal, dim=-1)
    view_dir = F.normalize(view_dir, dim=-1)

    NdotV = (normal * view_dir).sum(
        dim=-1, keepdim=True
    ).abs().clamp(0, 1)

    uv = torch.cat(
        [NdotV, roughness.clamp(0, 1)], dim=-1
    ).reshape(1, -1, 1, 2)

    # [P, 2]
    fg = dr.texture(
        brdf_lut,
        uv.contiguous(),
        filter_mode="linear",
        boundary_mode="clamp"
    ).reshape(-1, 2)

    A = fg[:, 0:1]
    B = fg[:, 1:2]

    # Integrated reflectance
    rho_d = (0.04 * A + B).clamp(0, 1)
    rho_m = (base_color * A + B).clamp(0, 1)

    # Material weights
    # [P, 3]
    w_r = (1 - metallicity) * rho_d + metallicity * rho_m

    w_d = (1 - metallicity) * (1 - rho_d) * (1 - transmission)

    w_t = (1 - metallicity) * (1 - rho_d) * transmission

    return w_r, w_d, w_t

def get_material_weights_view_consistent(
    normal,
    view_dir,
    roughness,
    metallicity,
    transmission,
    base_color,
    brdf_lut
):
    # normal:       [P, 3]
    # view_dir:     [P, 3]
    # roughness:    [P, 1]
    # metallicity:  [P, 1]
    # transmission: [P, 1]
    # base_color:   [P, 3]

    rho_d = torch.full_like(metallicity, 0.04)
    rho_m = base_color

    # Material weights
    # [P, 3]
    w_r = (1 - metallicity) * rho_d + metallicity * rho_m

    w_d = (1 - metallicity) * (1 - rho_d) * (1 - transmission)

    w_t = (1 - metallicity) * (1 - rho_d) * transmission

    return w_r, w_d, w_t


def get_brdf_reflectance(
    brdf_lut: torch.Tensor,
    view_dirs: torch.Tensor,
    base_color: torch.Tensor,
    specular: torch.Tensor,
    roughness: torch.Tensor,
    normal_map: torch.Tensor,
) -> torch.Tensor:
    """
    Args:
        brdf_lut:  [1, 256, 256, 2]
        view_dirs: [H, W, 3] or [K, H, W, 3]
        base_color: [K, 3, H, W]
        specular:   [K, 1, H, W] or [K, 3, H, W]
        roughness:  [K, 1, H, W]
        normal_map: [K, 3, H, W]

    Returns:
        Reflectance: [K, 3, H, W]
    """
    K, _, H, W = normal_map.shape

    # Convert channel-first maps to channel-last.
    n_map = normal_map.permute(0, 2, 3, 1)  # [K, H, W, 3]
    rough_map = roughness.permute(0, 2, 3, 1)  # [K, H, W, 1]

    # Support shared view directions or per-layer view directions.
    if view_dirs.ndim == 3:
        view_dirs = view_dirs.unsqueeze(0).expand(K, -1, -1, -1)
    elif view_dirs.shape[0] != K:
        raise ValueError("view_dirs must have K layers or be [H, W, 3].")

    # Cosine of angle between normal and view direction.
    NoV = saturate_dot(n_map, view_dirs)  # [K, H, W, 1]

    # BRDF LUT coordinates: [K, H, W, 2]
    fg_uv = torch.cat((NoV, rough_map), dim=-1).contiguous()

    # Expand the single LUT across the layer batch.
    lut = brdf_lut.expand(K, -1, -1, -1).contiguous()

    fg_lookup = dr.texture(
        lut,
        fg_uv,
        filter_mode="linear",
        boundary_mode="clamp",
    )  # [K, H, W, 2]

    # Fresnel reflectance at normal incidence.
    F0 = (1.0 - specular) * 0.04 + base_color * specular
    F0 = F0.permute(0, 2, 3, 1)  # [K, H, W, 3]

    # Split-sum approximation.
    reflectance = (
        F0 * fg_lookup[..., 0:1]
        + fg_lookup[..., 1:2]
    )

    return reflectance.permute(0, 3, 1, 2)  # [K, 3, H, W]