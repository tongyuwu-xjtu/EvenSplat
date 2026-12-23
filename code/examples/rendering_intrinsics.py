import math
from typing import Any
import torch.nn.functional as F

import torch
import torch.distributed
from torch import Tensor
from typing_extensions import Literal
from utils import quaternion_to_matrix

from gsplat.cuda._wrapper import (
    fully_fused_projection,
    isect_offset_encode,
    isect_tiles,
    rasterize_to_pixels,
    spherical_harmonics,
)
def rasterize_intrinsics(
    means: Tensor,
    quats: Tensor,
    scales: Tensor,
    opacities: Tensor,
    base_reflectance_sh: Tensor,
    viewmats: Tensor,
    Ks: Tensor,
    width: int,
    height: int,
    sh_degree: int,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    eps2d: float = 0.3,
    packed: bool = False,
    tile_size: int = 16,
    backgrounds: Tensor | None = None,
    absgrad: bool = False,
    rasterize_mode: Literal["classic", "antialiased"] = "classic",
) -> tuple[dict[str, Tensor], Tensor, dict[str, Any]]:

    meta = {}


    batch_dims = means.shape[:-2]
    num_batch_dims = len(batch_dims)

    B = math.prod(batch_dims)
    N = means.shape[-2]
    C = viewmats.shape[-3]
    I = B * C

    device = means.device

    proj_results = fully_fused_projection(
        means=means,
        covars=None,
        quats=quats,
        scales=scales,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        eps2d=eps2d,
        packed=packed,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        sparse_grad=False,
        calc_compensations=(rasterize_mode == "antialiased"),
        opacities=opacities,
    )
    if packed:
        (
            batch_ids,
            camera_ids,
            gaussian_ids,
            radii,
            means2d,
            depths,
            conics,
            compensations,
        ) = proj_results


        opacities_proj = opacities.view(B, N)[batch_ids, gaussian_ids]


        image_ids = batch_ids * C + camera_ids

    else:
        radii, means2d, depths, conics, compensations = proj_results


        opacities_proj = torch.broadcast_to(
            opacities[..., None, :], batch_dims + (C, N)
        )

        batch_ids, camera_ids, gaussian_ids, image_ids = None, None, None, None
    if compensations is not None:
        opacities_proj *= compensations


    meta.update(
        {
            "batch_ids": batch_ids,
            "camera_ids": camera_ids,
            "gaussian_ids": gaussian_ids,
            "radii": radii,
            "means2d": means2d,
            "depths": depths,
            "conics": conics,
            "opacities": opacities,
        }
    )

    campos = torch.inverse(viewmats)[..., :3, 3]

    if packed:

        dirs = (
            means.view(B, N, 3)[batch_ids, gaussian_ids]
            - campos.view(B, C, 3)[batch_ids, camera_ids]
        )
        masks = (radii > 0).all(dim=-1)

        shs = base_reflectance_sh.view(B, N, -1, 3)[batch_ids, gaussian_ids]

    else:

        dirs = means[..., None, :, :] - campos[..., None, :]

        masks = (radii > 0).all(dim=-1)

        shs = torch.broadcast_to(
            base_reflectance_sh[..., None, :, :, :], batch_dims + (C, N, -1, 3)
        )

    base_reflectance_rgb = spherical_harmonics(sh_degree, dirs, shs, masks=masks)

    base_reflectance_rgb = torch.clamp_min(base_reflectance_rgb + 0.5, 0.0)

    with torch.no_grad():

        rot_mats = quaternion_to_matrix(quats)


        _, min_scale_idx = torch.min(scales, dim=-1)

        original_shape = min_scale_idx.shape


        idx = min_scale_idx.view(-1, 1, 1).expand(-1, 3, 1)


        all_rots = rot_mats.view(-1, 3, 3)


        normals = torch.gather(all_rots, 2, idx).squeeze(-1)


        normals = normals.view(original_shape + (3,))

    if packed:
        world_positions = means.view(B, N, 3)[batch_ids, gaussian_ids]
        splat_normals = normals.view(B, N, 3)[batch_ids, gaussian_ids]

    else:
        world_positions = torch.broadcast_to(
            means[..., None, :, :], batch_dims + (C, N, 3)
        )
        splat_normals = torch.broadcast_to(
            normals[..., None, :, :], batch_dims + (C, N, 3)
        )
    properties_to_render = torch.cat(
        [base_reflectance_rgb, world_positions, depths.unsqueeze(-1), splat_normals],
        dim=-1,
    )
    tile_width = math.ceil(width / float(tile_size))
    tile_height = math.ceil(height / float(tile_size))


    tiles_per_gauss, isect_ids, flatten_ids = isect_tiles(
        means2d,
        radii,
        depths,
        tile_size,
        tile_width,
        tile_height,
        packed=packed,
        n_images=I,
        image_ids=image_ids,
    )

    isect_offsets = isect_offset_encode(isect_ids, I, tile_width, tile_height)
    isect_offsets = isect_offsets.reshape(batch_dims + (C, tile_height, tile_width))
    rendered_properties, render_alpha = rasterize_to_pixels(
        means2d,
        conics,
        properties_to_render,
        opacities_proj,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
        packed=packed,
        absgrad=absgrad,
    )
    reflectance_map = rendered_properties[..., :3]
    world_position_map = rendered_properties[..., 3:6]
    depth_map = rendered_properties[..., 6:7]
    world_normals_map = rendered_properties[..., 7:10]

    expected_depth_map = depth_map / render_alpha.clamp(min=1e-10)

    world_normal_map = F.normalize(world_normals_map, p=2, dim=-1, eps=1e-6)

    intrinsic_maps = {
        "reflectance": reflectance_map,
        "world_position": world_position_map,
        "depth": expected_depth_map,
        "world_normal": world_normal_map,
    }

    meta.update(
        {
            "tile_width": tile_width,
            "tile_height": tile_height,
            "tiles_per_gauss": tiles_per_gauss,
            "isect_ids": isect_ids,
            "flatten_ids": flatten_ids,
            "isect_offsets": isect_offsets,
            "width": width,
            "height": height,
            "tile_size": tile_size,
            "n_batches": B,
            "n_cameras": C,
        }
    )


    meta.update({"flatten_ids": flatten_ids})

    return intrinsic_maps, render_alpha, meta


def rasterize_intrinsics2(
    means: Tensor,
    quats: Tensor,
    scales: Tensor,
    opacities: Tensor,
    base_reflectance_sh: Tensor,
    viewmats: Tensor,
    Ks: Tensor,
    width: int,
    height: int,
    sh_degree: int,
    illumination_field: Any | None = None,

    local_exposure_field: Any | None = None,
    local_exposure_image_ids: Tensor | None = None,
    use_local_exposure: bool = False,

    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    eps2d: float = 0.3,
    packed: bool = False,
    tile_size: int = 16,
    backgrounds: Tensor | None = None,
    absgrad: bool = False,
    rasterize_mode: Literal["classic", "antialiased"] = "classic",
) -> tuple[dict[str, Tensor], Tensor, dict[str, Any]]:

    meta = {}

    batch_dims = means.shape[:-2]
    num_batch_dims = len(batch_dims)


    B = math.prod(batch_dims)


    N = means.shape[-2]


    C = viewmats.shape[-3]


    I = B * C

    device = means.device

    proj_results = fully_fused_projection(
        means=means,
        covars=None,
        quats=quats,
        scales=scales,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        eps2d=eps2d,
        packed=packed,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        sparse_grad=False,
        calc_compensations=(rasterize_mode == "antialiased"),
        opacities=opacities,
    )

    if packed:
        (
            batch_ids,
            camera_ids,
            gaussian_ids,
            radii,
            means2d,
            depths,
            conics,
            compensations,
        ) = proj_results


        opacities_proj = opacities.view(B, N)[batch_ids, gaussian_ids]


        image_ids = batch_ids * C + camera_ids

    else:
        radii, means2d, depths, conics, compensations = proj_results


        opacities_proj = torch.broadcast_to(
            opacities[..., None, :], batch_dims + (C, N)
        )

        batch_ids, camera_ids, gaussian_ids, image_ids = None, None, None, None
    if compensations is not None:
        opacities_proj *= compensations


    meta.update(
        {
            "batch_ids": batch_ids,
            "camera_ids": camera_ids,
            "gaussian_ids": gaussian_ids,
            "radii": radii,
            "means2d": means2d,
            "depths": depths,
            "conics": conics,
            "opacities": opacities,
        }
    )
    campos = torch.inverse(viewmats)[..., :3, 3]

    if packed:
        dirs = (
            means.view(B, N, 3)[batch_ids, gaussian_ids]
            - campos.view(B, C, 3)[batch_ids, camera_ids]
        )
        masks = (radii > 0).all(dim=-1)
        shs = base_reflectance_sh.view(B, N, -1, 3)[batch_ids, gaussian_ids]
    else:
        dirs = means[..., None, :, :] - campos[..., None, :]
        masks = (radii > 0).all(dim=-1)
        shs = torch.broadcast_to(
            base_reflectance_sh[..., None, :, :, :], batch_dims + (C, N, -1, 3)
        )
    base_reflectance_rgb = spherical_harmonics(sh_degree, dirs, shs, masks=masks)
    base_reflectance_rgb = torch.clamp_min(base_reflectance_rgb + 0.5, 0.0)

    with torch.no_grad():

        rot_mats = quaternion_to_matrix(quats)
        _, min_scale_idx = torch.min(scales, dim=-1)
        original_shape = min_scale_idx.shape
        idx = min_scale_idx.view(-1, 1, 1).expand(-1, 3, 1)
        all_rots = rot_mats.view(-1, 3, 3)

        normals = torch.gather(all_rots, 2, idx).squeeze(-1)
        normals = normals.view(original_shape + (3,))

    if packed:
        raise NotImplementedError("Gaussian-level illumination packed=False")

    else:
        world_positions = torch.broadcast_to(
            means[..., None, :, :], batch_dims + (C, N, 3)
        )
        splat_normals = torch.broadcast_to(
            normals[..., None, :, :], batch_dims + (C, N, 3)
        )
    if illumination_field is not None:

        flat_visible = masks.reshape(-1)
        flat_reflectance = base_reflectance_rgb.reshape(-1, 3)
        flat_lit_rgb = flat_reflectance.clone()
        flat_lit_A = torch.ones_like(flat_reflectance)

        if flat_visible.any():

            gaussian_view_dirs = campos[..., :, None, :] - world_positions
            gaussian_view_dirs = F.normalize(gaussian_view_dirs, dim=-1)

            flat_positions = world_positions.reshape(-1, 3)
            flat_view_dirs = gaussian_view_dirs.reshape(-1, 3)
            flat_normals = splat_normals.reshape(-1, 3)

            visible_positions = flat_positions[flat_visible]
            visible_view_dirs = flat_view_dirs[flat_visible]
            visible_normals = flat_normals[flat_visible]
            visible_reflectance = flat_reflectance[flat_visible]

            illum_A, illum_b = illumination_field(
                visible_positions,
                view_dirs=visible_view_dirs,
                normals=visible_normals,
            )

            visible_lit_rgb = illum_A * visible_reflectance

            visible_lit_A = torch.clamp(illum_A, 0.0, 4.0)

            flat_lit_rgb[flat_visible] = visible_lit_rgb

            flat_lit_A[flat_visible] = visible_lit_A

        gaussian_lit_rgb = flat_lit_rgb.view_as(base_reflectance_rgb)
        gaussian_lit_A = flat_lit_A.view_as(base_reflectance_rgb)

    else:

        gaussian_lit_rgb = base_reflectance_rgb


        gaussian_lit_A = torch.ones_like(base_reflectance_rgb)

    properties_to_render = torch.cat(
        [
            gaussian_lit_rgb,
            gaussian_lit_A,
            base_reflectance_rgb,
            depths.unsqueeze(-1),
        ],
        dim=-1,
    )

    tile_width = math.ceil(width / float(tile_size))
    tile_height = math.ceil(height / float(tile_size))
    tiles_per_gauss, isect_ids, flatten_ids = isect_tiles(
        means2d,
        radii,
        depths,
        tile_size,
        tile_width,
        tile_height,
        packed=packed,
        n_images=I,
        image_ids=image_ids,
    )

    isect_offsets = isect_offset_encode(isect_ids, I, tile_width, tile_height)
    isect_offsets = isect_offsets.reshape(batch_dims + (C, tile_height, tile_width))

    rendered_properties, render_alpha = rasterize_to_pixels(
        means2d,
        conics,
        properties_to_render,
        opacities_proj,
        width,
        height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
        packed=packed,
        absgrad=absgrad,
    )

    rgb_map = rendered_properties[..., :3]
    illumination_map = rendered_properties[..., 3:6]
    reflectance_map = rendered_properties[..., 6:9]
    depth_map = rendered_properties[..., 9:10]
    local_exposure_map = torch.ones_like(illumination_map[..., :1])
    local_log_exposure_map = torch.zeros_like(illumination_map[..., :1])

    expected_depth_map = depth_map / render_alpha.clamp(min=1e-10)

    intrinsic_maps = {
        "reflectance": reflectance_map,
        "rgb": rgb_map,
        "depth": expected_depth_map,
        "illumination": illumination_map,
        "local_illumination":local_exposure_map,
    }

    meta.update(
        {
            "tile_width": tile_width,
            "tile_height": tile_height,
            "tiles_per_gauss": tiles_per_gauss,
            "isect_ids": isect_ids,
            "flatten_ids": flatten_ids,
            "isect_offsets": isect_offsets,
            "width": width,
            "height": height,
            "tile_size": tile_size,
            "n_batches": B,
            "n_cameras": C,
        }
    )
    meta.update({"flatten_ids": flatten_ids})
    return intrinsic_maps, render_alpha, meta