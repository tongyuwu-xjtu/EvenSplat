import json
import math
import os
import copy
import cv2
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio
import numpy as np
import optuna
import torch
import torch.nn.functional as F
import tqdm
import tyro
import yaml
from scipy import stats
from torch import Tensor, nn, GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import (
    ExponentialLR,
    ChainedScheduler,
    CosineAnnealingLR,
)
from torch.utils.checkpoint import checkpoint
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from typing_extensions import Literal

from datasets.colmap import Dataset, Parser
from datasets.traj import (
    generate_ellipse_path_z,
    generate_interpolated_path,
    generate_spiral_path,
)
from config import Config as BaseConfig
from rendering_intrinsics import rasterize_intrinsics2
from utils import AutomaticWeightedLoss, CameraResponseNet, IlluminationField2, LocalExposureMap
from gsplat.distributed import cli
from losses import (
    ExposureLoss,
    SpatialLoss,
    AdaptiveCurveLoss,
    EdgeAwareSmoothingLoss,
    HistogramLoss,
    WhitePreservationLoss,
    PerceptualColorLoss,
    ChromaLoss, ExclusionLoss, GeometryAwareSmoothingLoss, TotalVariationLoss,
)
from gsplat import export_splats, rasterization
from gsplat.optimizers import SelectiveAdam
from gsplat.strategy import MCMCStrategy, DefaultStrategy
from utils import (
    knn,
    rgb_to_sh,
    set_random_seed,
)
from retinex import MultiScaleRetinexNet


@dataclass
class Config(BaseConfig):

    retinex3d_freeze_step: int = 3000
    eval_render_train_and_test: bool = True
    eval_save_complete_suite: bool = True
    eval_output_render: bool = True
    eval_output_enh: bool = True
def unwrap_ddp(module):
    return module.module if isinstance(module, DDP) else module
def create_splats_with_optimizers(
        parser: Parser,
        init_type: str = "sfm",
        init_num_pts: int = 100_000,
        init_extent: float = 3.0,
        init_opacity: float = 0.1,
        init_scale: float = 1.0,
        means_lr: float = 1.6e-4,
        scales_lr: float = 5e-3,
        opacities_lr: float = 5e-2,
        quats_lr: float = 1e-3,
        sh0_lr: float = 2.5e-3,
        shN_lr: float = 2.5e-3 / 20,
        scene_scale: float = 1.0,
        sh_degree: int = 3,
        sparse_grad: bool = False,
        visible_adam: bool = False,
        batch_size: int = 1,
        feature_dim: int | None = None,
        device: str = "cuda",
        world_rank: int = 0,
        world_size: int = 1,
) -> tuple[
    torch.nn.ParameterDict,
    dict[str, torch.optim.Adam | torch.optim.SparseAdam | SelectiveAdam],
]:
    if init_type == "sfm":
        points = torch.from_numpy(parser.points).float()
        rgbs = torch.from_numpy(parser.points_rgb / 255.0).float()
    elif init_type == "random":
        points = init_extent * scene_scale * (torch.rand((init_num_pts, 3)) * 2 - 1)
        rgbs = torch.rand((init_num_pts, 3))
    else:
        raise ValueError("Please specify a correct init_type: sfm or random")

    dist2_avg = (knn(points)[:, 1:] ** 2).mean(dim=-1)
    dist_avg = torch.sqrt(dist2_avg)
    scales = torch.log(dist_avg * init_scale).unsqueeze(-1).repeat(1, 3)

    points = points[world_rank::world_size]
    rgbs = rgbs[world_rank::world_size]
    scales = scales[world_rank::world_size]

    N = points.shape[0]
    quats = torch.rand((N, 4))
    opacities = torch.logit(torch.full((N,), init_opacity))

    params = [
        ("means", torch.nn.Parameter(points), means_lr * scene_scale),
        ("scales", torch.nn.Parameter(scales), scales_lr),
        ("quats", torch.nn.Parameter(quats), quats_lr),
        ("opacities", torch.nn.Parameter(opacities), opacities_lr),
    ]

    if feature_dim is None:
        colors = torch.zeros((N, (sh_degree + 1) ** 2, 3))
        colors[:, 0, :] = rgb_to_sh(rgbs)
        params.append(("sh0", torch.nn.Parameter(colors[:, :1, :].contiguous()), sh0_lr))
        params.append(("shN", torch.nn.Parameter(colors[:, 1:, :].contiguous()), shN_lr))
    else:
        features = torch.rand(N, feature_dim)
        params.append(("features", torch.nn.Parameter(features), sh0_lr))
        colors = torch.logit(rgbs)
        params.append(("colors", torch.nn.Parameter(colors), sh0_lr))

    splats = torch.nn.ParameterDict({n: v for n, v, _ in params}).to(device)

    BS = batch_size * world_size

    if sparse_grad:
        optimizer_class = torch.optim.SparseAdam
    elif visible_adam:
        optimizer_class = SelectiveAdam
    else:
        optimizer_class = torch.optim.Adam

    optimizers = {
        name: optimizer_class(
            [{"params": splats[name], "lr": lr * math.sqrt(BS), "name": name}],
            eps=1e-15 / math.sqrt(BS),
            betas=(1 - BS * (1 - 0.9), 1 - BS * (1 - 0.999)),
            fused=True
        )
        for name, _, lr in params
    }

    return splats, optimizers


class Runner:
    def __init__(
            self, local_rank: int, world_rank, world_size: int, cfg: Config
    ) -> None:
        self.start_time = time.time()
        set_random_seed(42 + local_rank)

        self.cfg = cfg

        self.use_crn = bool(getattr(cfg, "use_crn", True))
        if world_rank == 0:
            print(f"[CRN] enabled={self.use_crn}")
        self.world_rank = world_rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.device = f"cuda:{local_rank}"
        cfg.result_dir.mkdir(exist_ok=True, parents=True)
        self.ckpt_dir = cfg.result_dir / "ckpts"
        self.ckpt_dir.mkdir(exist_ok=True, parents=True)
        self.stats_dir = cfg.result_dir / "stats"
        self.stats_dir.mkdir(exist_ok=True, parents=True)
        self.render_dir = cfg.result_dir / "renders"
        self.render_dir.mkdir(exist_ok=True, parents=True)
        self.render_train_dir = self.render_dir / "train"
        self.render_test_dir = self.render_dir / "test"
        self.render_train_dir.mkdir(exist_ok=True, parents=True)
        self.render_test_dir.mkdir(exist_ok=True, parents=True)
        self.ply_dir = cfg.result_dir / "ply"
        self.ply_dir.mkdir(exist_ok=True, parents=True)
        self.writer = SummaryWriter(log_dir=str(cfg.result_dir / "tb"))
        self.parser = Parser(
            data_dir=str(cfg.data_dir),
            normalize=cfg.normalize_world_space,
            test_every=cfg.test_every,
            factor=cfg.data_factor,
        )

        self.scaler = GradScaler(enabled=False)

        self.trainset = Dataset(
            self.parser,
            patch_size=cfg.patch_size,
            load_depths=cfg.depth_loss,
        )
        self.valset = Dataset(self.parser, split="val")
        self.train_evalset = Dataset(
            self.parser,
            split="train",
            patch_size=None,
            load_depths=False,
        )
        self.scene_scale = self.parser.scene_scale * 1.1 * cfg.global_scale
        print("Scene scale:", self.scene_scale)


        self.illumination_field = IlluminationField2(
            self.scene_scale,
            use_view_dirs=True,
            use_normals=True,
        ).to(self.device)

        if world_size > 1:
            self.illumination_field = DDP(
                self.illumination_field,
                device_ids=[local_rank],
            )

        self.illum_field_optimizer = torch.optim.Adam(
            self.illumination_field.parameters(), lr=6e-5, fused=True
        )

        self.camera_response_net = CameraResponseNet(
            embedding_dim=cfg.retinex_embedding_dim
        ).to(self.device)

        if world_size > 1:
            self.camera_response_net = DDP(
                self.camera_response_net,
                device_ids=[local_rank],
            )

        self.camera_response_optimizer = torch.optim.Adam(
            self.camera_response_net.parameters(), lr=3e-4, fused=True
        )

        num_train_images = len(self.trainset)


        self.use_local_exposure = bool(getattr(cfg, "use_local_exposure", False))
        self.local_exposure_start_step = int(getattr(cfg, "local_exposure_start_step", 5000))
        self.local_exposure_ramp_steps = int(getattr(cfg, "local_exposure_ramp_steps", 1000))
        self.local_exposure_max_log_gain = float(getattr(cfg, "local_exposure_max_log_gain", 1.5))
        raw_retinex2d_stop_start_step = int(
            getattr(cfg, "retinex2d_loss_stop_start_step", -1)
        )
        raw_retinex2d_stop_ramp_steps = int(
            getattr(cfg, "retinex2d_loss_stop_ramp_steps", -1)
        )
        if raw_retinex2d_stop_start_step < 0:
            self.retinex2d_loss_stop_start_step = (
                self.local_exposure_start_step if self.use_local_exposure else -1
            )
        else:
            self.retinex2d_loss_stop_start_step = raw_retinex2d_stop_start_step

        if raw_retinex2d_stop_ramp_steps < 0:
            self.retinex2d_loss_stop_ramp_steps = self.local_exposure_ramp_steps
        else:
            self.retinex2d_loss_stop_ramp_steps = raw_retinex2d_stop_ramp_steps

        if self.world_rank == 0:
            print(
                "[Retinex2DStop] "
                f"enabled={self.retinex2d_loss_stop_start_step >= 0}, "
                f"start={self.retinex2d_loss_stop_start_step}, "
                f"ramp_steps={self.retinex2d_loss_stop_ramp_steps}"
            )
        self.relative_guidance_tau = float(getattr(cfg, "relative_guidance_tau", 0.45))
        self.relative_guidance_sharpness = float(getattr(cfg, "relative_guidance_sharpness", 8.0))
        self.relative_guidance_floor = float(getattr(cfg, "relative_guidance_floor", 0.15))
        self.lambda_local_comp_small = float(getattr(cfg, "lambda_local_comp_small", 0.001))
        self.lambda_local_comp_tv = float(getattr(cfg, "lambda_local_comp_tv", 0.01))
        self.lambda_local_comp_outside = float(getattr(cfg, "lambda_local_comp_outside", 0.01))
        self.lambda_local_comp_guidance = float(getattr(cfg, "lambda_local_comp_guidance", 0.0005))
        self.lambda_local_comp_negative = float(getattr(cfg, "lambda_local_comp_negative", 0.005))

        sample_item = self.trainset[0]
        sample_image = sample_item["image"]

        if torch.is_tensor(sample_image):
            sample_height = int(sample_image.shape[0])
            sample_width = int(sample_image.shape[1])
        else:
            sample_image = np.asarray(sample_image)
            sample_height = int(sample_image.shape[0])
            sample_width = int(sample_image.shape[1])

        local_downscale = int(
            getattr(
                cfg,
                "local_exposure_downscale",
                16,
            )
        )
        local_grid_height = max(
            1,
            math.ceil(sample_height / local_downscale)
        )
        local_grid_width = max(
            1,
            math.ceil(sample_width / local_downscale)
        )

        self.local_exposure_field = LocalExposureMap(
            num_images=num_train_images,
            grid_height=local_grid_height,
            grid_width=local_grid_width,
            max_log_gain=self.local_exposure_max_log_gain,
            out_ch=int(
                getattr(
                    cfg,
                    "local_exposure_out_ch",
                    1,
                )
            ),
        ).to(self.device)

        if world_size > 1:
            self.local_exposure_field = DDP(
                self.local_exposure_field,
                device_ids=[local_rank],
            )

        self.local_exposure_optimizer = torch.optim.Adam(
            self.local_exposure_field.parameters(),
            lr=float(getattr(cfg, "local_exposure_lr", 1e-3)),
            fused=True,
        )
        self.use_relative_illumination = bool(getattr(cfg, "use_relative_illumination", False))
        self.relative_illumination_eps = float(getattr(cfg, "relative_illumination_eps", 1e-6))
        self.relative_illumination_min = float(getattr(cfg, "relative_illumination_min", 0.05))
        if self.world_rank == 0:
            print(
                "[RelativeIllumination] "
                f"enabled={self.use_relative_illumination}, "
                f"eps={self.relative_illumination_eps:g}, "
                f"min={self.relative_illumination_min:g}"
            )
        self.appearance_embeds = torch.nn.Embedding(
            num_train_images, cfg.retinex_embedding_dim
        ).to(self.device)

        if world_size > 1:
            self.appearance_embeds = DDP(
                self.appearance_embeds,
                device_ids=[local_rank],
            )

        self.appearance_embeds_optimizer = torch.optim.Adam(
            self.appearance_embeds.parameters(), lr=6e-3, fused=True
        )

        self.loss_perceptual_colour = PerceptualColorLoss().to(self.device)
        self.loss_exposure = ExposureLoss(patch_size=cfg.exposure_loss_patch_size,
                                          mean_val=cfg.exposure_mean_val).to(self.device)
        self.loss_spatial = SpatialLoss().to(self.device)
        self.loss_adaptive_curve = AdaptiveCurveLoss(
            learn_lambdas=cfg.learn_adaptive_curve_lambdas,
        ).to(self.device)
        self.loss_edge_aware_smooth = EdgeAwareSmoothingLoss().to(self.device)
        self.histogram_loss = HistogramLoss().to(self.device)
        self.loss_white_preservation = WhitePreservationLoss(
            luminance_threshold=cfg.luminance_threshold,
            chroma_tolerance=cfg.chroma_tolerance,
            gain=cfg.gain,
        ).to(self.device)
        self.loss_chroma = ChromaLoss().to(self.device)

        self.loss_tv = TotalVariationLoss().to(self.device)
        self.loss_geometry_smooth = GeometryAwareSmoothingLoss().to(self.device)
        self.exclusion_loss = ExclusionLoss().to(self.device)
        self.exposure_loss = ExposureLoss(patch_size=16, mean_val=0.5).to(self.device)


        target_hist = torch.tensor(stats.norm.pdf(
            np.linspace(0, 1, 255), loc=0.5, scale=0.2
        ), dtype=torch.float32, device=self.device)

        self.target_histogram_dist = nn.Parameter(target_hist)

        self.fallback_lambdas = {
            "reflect_spa": cfg.lambda_reflect,
            "perceptual_color": cfg.lambda_perceptual_color,
            "exposure_val": cfg.lambda_illum_exposure,
            "adaptive_curve": cfg.lambda_illum_curve,
            "smooth_edge_aware": cfg.lambda_edge_aware_smooth,
            "white_preservation": cfg.lambda_white_preservation,
            "histogram_loss": cfg.lambda_histogram,
            "variance": cfg.lambda_illum_variance,
            "chroma": cfg.lambda_chroma,
        }

        self.loss_names = [
            "reflect_spa", "perceptual_color", "exposure_val",
            "adaptive_curve", "smooth_edge_aware",
            "white_preservation", "histogram_loss", "variance", "chroma"
        ]

        self.fixed_losses = [
            "smooth_edge_aware",
        ]

        retinex_in_channels = 3
        retinex_out_channels = 3

        self.retinex_net = MultiScaleRetinexNet(
            in_channels=retinex_in_channels,
            out_channels=retinex_out_channels,
            embed_dim=cfg.retinex_embedding_dim,
        ).to(self.device)

        if world_size > 1:
            self.retinex_net = DDP(self.retinex_net, device_ids=[local_rank])


        self.retinex_embed_dim = cfg.retinex_embedding_dim

        param_groups = [
            {"params": self.retinex_net.parameters(), "lr": cfg.retinex_opt_lr * math.sqrt(cfg.batch_size)},
            {"params": self.target_histogram_dist, "lr": 1e-3}
        ]


        if cfg.learn_adaptive_curve_lambdas:
            param_groups.append({"params": self.loss_adaptive_curve.parameters(), "lr": 1e-3})


        if cfg.uncertainty_weighting:

            self.awl = AutomaticWeightedLoss(2).to(self.device)
            param_groups.append({"params": self.awl.parameters(), "lr": cfg.loss_opt_lr})

        if cfg.learnt_weighting:
            self.lambda_predictor = nn.Sequential(
                nn.Linear(cfg.retinex_embedding_dim, 64),
                nn.LeakyReLU(),
                nn.Linear(64, len(self.loss_names)),
                nn.Softplus()
            ).to(self.device)
            torch.nn.init.constant_(self.lambda_predictor[-2].bias, 0.54)

            param_groups.append({"params": self.lambda_predictor.parameters(), "lr": cfg.loss_opt_lr})


        self.retinex_optimiser = torch.optim.Adam(
            param_groups,
            fused=True
        )

        feature_dim = None
        self.splats, self.optimizers = create_splats_with_optimizers(
            self.parser,
            init_type=cfg.init_type,
            init_num_pts=cfg.init_num_pts,
            init_extent=cfg.init_extent,
            init_opacity=cfg.init_opa,
            init_scale=cfg.init_scale,
            means_lr=cfg.means_lr,
            scales_lr=cfg.scales_lr,
            opacities_lr=cfg.opacities_lr,
            quats_lr=cfg.quats_lr,
            sh0_lr=cfg.sh0_lr,
            shN_lr=cfg.shN_lr,
            scene_scale=self.scene_scale,
            sh_degree=cfg.sh_degree,
            batch_size=cfg.batch_size,
            feature_dim=feature_dim,
            device=self.device,
            world_rank=world_rank,
            world_size=world_size,
        )
        print("Model initialized. Number of GS:", len(self.splats["means"]))

        self.cfg.strategy.check_sanity(self.splats, self.optimizers)
        if isinstance(self.cfg.strategy, DefaultStrategy):
            self.strategy_state = self.cfg.strategy.initialize_state(
                scene_scale=self.scene_scale
            )
        elif isinstance(self.cfg.strategy, MCMCStrategy):
            self.strategy_state = self.cfg.strategy.initialize_state()

        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)

        if cfg.lpips_net == "alex":
            self.lpips = LearnedPerceptualImagePatchSimilarity(normalize=True).to(
                self.device
            )
        elif cfg.lpips_net == "vgg":
            self.lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg").to(
                self.device
            )

        n_gauss = len(self.splats["means"])
        self.running_stats = {
            "grad2d": torch.zeros(n_gauss, device=self.device),
            "count": torch.zeros(n_gauss, device=self.device, dtype=torch.int),
        }
    def make_relative_illumination_map(self, illum: Tensor) -> Tensor:
        illum_min = illum.amin(dim=(1, 2), keepdim=True)
        illum_max = illum.amax(dim=(1, 2), keepdim=True)

        relative = (illum - illum_min) / (
            illum_max - illum_min + self.relative_illumination_eps
        )
        return torch.clamp(relative, 0.0, 1.0)

    def make_relative_guidance_map(self, relative_illum: Tensor, out_ch: int = 1) -> Tensor:
        guide = torch.sigmoid(
            self.relative_guidance_sharpness * (relative_illum - self.relative_guidance_tau)
        )
        guide = self.relative_guidance_floor + (1.0 - self.relative_guidance_floor) * guide
        guide = torch.clamp(guide, 0.0, 1.0)

        if out_ch == 1 and guide.shape[-1] == 3:
            guide = (
                0.299 * guide[..., 0:1]
                + 0.587 * guide[..., 1:2]
                + 0.114 * guide[..., 2:3]
            )
        elif out_ch == 3 and guide.shape[-1] == 1:
            guide = guide.repeat(1, 1, 1, 3)

        return guide

    def get_local_exposure_ramp(self, step: int) -> float:
        if not self.use_local_exposure:
            return 0.0

        if step < self.local_exposure_start_step:
            return 0.0

        ramp_steps = max(1, int(self.local_exposure_ramp_steps))
        t = float(step - self.local_exposure_start_step) / float(ramp_steps)
        t = max(0.0, min(1.0, t))
        return t * t * (3.0 - 2.0 * t)

    def get_retinex2d_loss_weight(self, step: int) -> float:
        start = int(self.retinex2d_loss_stop_start_step)
        if start < 0:
            return 1.0

        if step < start:
            return 1.0

        ramp_steps = max(1, int(self.retinex2d_loss_stop_ramp_steps))
        t = float(step - start) / float(ramp_steps)
        t = max(0.0, min(1.0, t))
        smooth = t * t * (3.0 - 2.0 * t)
        return max(0.0, min(1.0, 1.0 - smooth))
    
    def get_exposure_loss_weight(self, step: int) -> float:
        """
        Exposure loss weight schedule.

        Before decay_start_step:
            weight = exposure_weight_start

        Between decay_start_step and decay_end_step:
            linearly decay from exposure_weight_start to exposure_weight_end

        After decay_end_step:
            weight = exposure_weight_end
        """
        start_weight = float(self.cfg.exposure_weight_start)
        end_weight = float(self.cfg.exposure_weight_end)

        start_step = int(self.cfg.exposure_decay_start_step)
        end_step = int(self.cfg.exposure_decay_end_step)

        if step <= start_step:
            return start_weight

        if step >= end_step:
            return end_weight

        if end_step <= start_step:
            return end_weight

        progress = float(step - start_step) / float(end_step - start_step)

        return start_weight + progress * (end_weight - start_weight)
    


    def local_compensation_tv_loss(self, delta_local: Tensor) -> Tensor:
        loss = torch.zeros((), device=delta_local.device, dtype=delta_local.dtype)
        if delta_local.shape[1] > 1:
            loss = loss + (delta_local[:, 1:, :, :] - delta_local[:, :-1, :, :]).abs().mean()
        if delta_local.shape[2] > 1:
            loss = loss + (delta_local[:, :, 1:, :] - delta_local[:, :, :-1, :]).abs().mean()
        return loss
    def rasterize_splats(
            self,
            camtoworlds: Tensor,
            Ks: Tensor,
            width: int,
            height: int,
            masks: Tensor | None = None,
            **kwargs,
    ) -> (
            tuple[Tensor, Tensor, dict[str, Any]]
    ):
        means = self.splats["means"]
        quats = self.splats["quats"]
        scales = torch.exp(self.splats["scales"])
        opacities = torch.sigmoid(self.splats["opacities"])

        colors = torch.cat([self.splats["sh0"], self.splats["shN"]], 1)

        rasterize_mode: Literal["antialiased", "classic"] = (
            "classic"
        )

        (
            render_colours,
            render_alphas,
            info,
        ) = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=torch.linalg.inv(camtoworlds.float()),
            Ks=Ks,
            width=width,
            height=height,
            packed=False,
            absgrad=(
                self.cfg.strategy.absgrad
                if isinstance(self.cfg.strategy, DefaultStrategy)
                else False
            ),
            rasterize_mode=rasterize_mode,
            **kwargs,
        )

        return (
            render_colours,
            render_alphas,
            info,
        )

    def get_retinex_output(
            self, pixels: Tensor, retinex_embedding: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        input_image_for_net = pixels.permute(0, 3, 1, 2)

        log_illumination_map = checkpoint(
            self.retinex_net,
            input_image_for_net,
            retinex_embedding,
            use_reentrant=False,
        )

        illumination_map = 0.05+3.95*torch.sigmoid(log_illumination_map)

        if not self.cfg.allow_chromatic_illumination:
            illum_gray = illumination_map.mean(dim=1, keepdim=True)
            max_rgb_channel, _ = torch.max(input_image_for_net, dim=1, keepdim=True)
            illum_gray = torch.maximum(illum_gray, max_rgb_channel + 1e-6)
            illumination_map = illum_gray.repeat(1, 3, 1, 1)
        else:
            illumination_map = torch.maximum(illumination_map, input_image_for_net + 1e-6)
        illumination_map = torch.clamp(illumination_map, 0.05, 4.0)
        reflectance_map = input_image_for_net / (illumination_map + 1e-6)


        reflectance_map = torch.clamp(reflectance_map, 0.0, 1.0).nan_to_num()

        return (
            input_image_for_net,
            illumination_map,
            reflectance_map,
        )

    def compute_sparse_depth_loss(
            self,
            intrinsic_maps: dict[str, Tensor],
            camtoworlds: Tensor,
            sparse_points: Tensor,
            sparse_depths: Tensor,
            height: int,
            width: int,
    ) -> Tensor:
        """
        Sparse COLMAP depth supervision.

        Uses intrinsic_maps["depth"] directly.
        Dataset(load_depths=True) returns:
        sparse_points: [B, N, 2] or [N, 2], pixel coordinates in (x, y)
        sparse_depths: [B, N] or [N], COLMAP sparse depths
        """
        device = camtoworlds.device

        if "depth" not in intrinsic_maps:
            if self.world_rank == 0 and not getattr(self, "_warned_no_depth_for_depth_loss", False):
                print("[DepthLoss Warning] intrinsic_maps has no 'depth'; skip depth loss.")
                self._warned_no_depth_for_depth_loss = True
            return torch.zeros((), device=device)

        render_depth = intrinsic_maps["depth"]

        if render_depth.ndim != 4 or render_depth.shape[-1] != 1:
            if self.world_rank == 0 and not getattr(self, "_warned_bad_depth_shape", False):
                print(f"[DepthLoss Warning] bad depth shape: {tuple(render_depth.shape)}; skip depth loss.")
                self._warned_bad_depth_shape = True
            return torch.zeros((), device=device)

        B = render_depth.shape[0]

        sparse_points = sparse_points.to(device).float()
        sparse_depths = sparse_depths.to(device).float()

        if sparse_points.ndim == 2:
            sparse_points = sparse_points.unsqueeze(0)

        if sparse_depths.ndim == 1:
            sparse_depths = sparse_depths.unsqueeze(0)

        losses = []

        for b in range(min(B, sparse_points.shape[0])):
            pts = sparse_points[b]
            deps = sparse_depths[b]

            if pts.numel() == 0 or deps.numel() == 0:
                continue

            valid = (
                torch.isfinite(pts).all(dim=-1)
                & torch.isfinite(deps)
                & (deps > 0)
                & (pts[:, 0] >= 0) & (pts[:, 0] <= width - 1)
                & (pts[:, 1] >= 0) & (pts[:, 1] <= height - 1)
            )

            pts = pts[valid]
            deps = deps[valid]

            if pts.shape[0] == 0:
                continue


            max_depth_points = 4096*2
            if pts.shape[0] > max_depth_points:
                sel = torch.randperm(pts.shape[0], device=device)[:max_depth_points]
                pts = pts[sel]
                deps = deps[sel]
            grid_x = pts[:, 0] / max(width - 1, 1) * 2.0 - 1.0
            grid_y = pts[:, 1] / max(height - 1, 1) * 2.0 - 1.0
            grid = torch.stack([grid_x, grid_y], dim=-1).view(1, -1, 1, 2)

            depth_map_b = render_depth[b:b + 1].permute(0, 3, 1, 2)

            pred = F.grid_sample(
                depth_map_b,
                grid,
                mode="bilinear",
                padding_mode="border",
                align_corners=True,
            ).view(-1)

            valid_pred = torch.isfinite(pred) & (pred > 0)

            pred = pred[valid_pred]
            target = deps[valid_pred]

            if pred.numel() == 0:
                continue
            losses.append(F.smooth_l1_loss(pred, target, beta=0.05))

        if len(losses) == 0:
            return torch.zeros((), device=device)

        return torch.stack(losses).mean()

    def retinex_train_step(self, images_ids: Tensor, pixels: Tensor, step: int) -> tuple[
        Tensor, Tensor, Tensor, Tensor]:
        cfg = self.cfg
        device = self.device
        retinex_embedding = self.appearance_embeds(images_ids)
        (
            input_image_for_net,
            illumination_map,
            reflectance_map,
        ) = self.get_retinex_output(pixels=pixels, retinex_embedding=retinex_embedding)
        if cfg.loss_adaptive_curve:
            loss_adaptive_curve = self.loss_adaptive_curve(reflectance_map)
        else:
            loss_adaptive_curve = torch.tensor(0.0, device=device)

        if cfg.loss_exposure:
            loss_exposure_val = self.loss_exposure(reflectance_map)
        else:
            loss_exposure_val = torch.tensor(0.0, device=device)

        if cfg.loss_reflectance_spa:

            loss_reflectance_spa = self.loss_spatial(
                input_image_for_net, reflectance_map, contrast=0.5
            )
        else:
            loss_reflectance_spa = torch.tensor(0.0, device=device)

        if cfg.loss_smooth_edge_aware:
            loss_smooth_edge_aware = self.loss_edge_aware_smooth(
                illumination_map, input_image_for_net
            )
        else:
            loss_smooth_edge_aware = torch.tensor(0.0, device=device)

        if cfg.loss_white_preservation:
            loss_white_preservation = self.loss_white_preservation(
                input_image=pixels, reflectance_map=reflectance_map.permute(0, 2, 3, 1),
            )
        else:
            loss_white_preservation = torch.tensor(0.0, device=device)

        if cfg.loss_histogram:
            loss_histogram = self.histogram_loss(reflectance_map, self.target_histogram_dist)
        else:
            loss_histogram = torch.tensor(0.0, device=device)

        if cfg.loss_perceptual_color:
            loss_perceptual_color = self.loss_perceptual_colour(
                reflectance_map,
                input_image_for_net,
            )
        else:
            loss_perceptual_color = torch.tensor(0.0, device=device)

        if cfg.loss_variance:
            illumination_std = torch.std(illumination_map, dim=[2, 3])
            loss_variance = -torch.mean(illumination_std) + 1e-6
        else:
            loss_variance = torch.tensor(0.0, device=device)

        if cfg.loss_chroma:
            loss_chroma = self.loss_chroma(illumination_map)
        else:
            loss_chroma = torch.tensor(0.0, device=device)

        individual_losses = {
            "reflect_spa": loss_reflectance_spa,
            "perceptual_color": loss_perceptual_color,
            "exposure_val": loss_exposure_val,
            "adaptive_curve": loss_adaptive_curve,
            "smooth_edge_aware": loss_smooth_edge_aware,
            "white_preservation": loss_white_preservation,
            "histogram_loss": loss_histogram,
            "variance": loss_variance,
            "chroma": loss_chroma,
        }
        for name, loss_value in individual_losses.items():
            if not torch.isfinite(loss_value).all():
                print(f"[NaN DETECTED] retinex loss item: {name}")
                print(f"value = {loss_value}")
                raise RuntimeError(f"NaN in retinex loss: {name}")

        if False:
            awl_individual_losses = {k: v for k, v in individual_losses.items() if k not in self.fixed_losses}
            total_loss = self.awl(*awl_individual_losses.values())

            for i, name in enumerate(self.fixed_losses):
                total_loss += self.fallback_lambdas[name] * individual_losses[name]
        elif cfg.learnt_weighting:
            predicted_lambdas_vector = self.lambda_predictor(retinex_embedding.detach())
            total_loss = 0
            avg_predicted_lambdas = predicted_lambdas_vector.mean(dim=0)

            for i, loss in enumerate(individual_losses.values()):
                total_loss += avg_predicted_lambdas[i] * loss
        else:
            total_loss = torch.zeros((), device=device)

            for name, loss_value in individual_losses.items():
                weight = self.fallback_lambdas.get(name, 1.0)
                if name == "exposure_val":
                    weight = self.get_exposure_loss_weight(step)

                if weight == 0.0:
                    continue

                if not torch.isfinite(loss_value).all():
                    print(f"[NaN DETECTED] active retinex loss item: {name}")
                    print(f"weight = {weight}")
                    print(f"value = {loss_value}")
                    raise RuntimeError(f"NaN in active retinex loss: {name}")

                total_loss = total_loss + weight * loss_value

        if step % self.cfg.tb_every == 0:
            self.writer.add_scalar("retinex_net/total_loss", total_loss.item(), step)

            for name in individual_losses.keys():
                unweighted_loss = individual_losses[name].item()
                self.writer.add_scalar(
                    f"train/loss_{name}_unweighted", unweighted_loss, step
                )

                self.writer.add_scalar(
                    f"train/loss_{name}_weighted",
                    (unweighted_loss * (self.fallback_lambdas[name] if name in self.fallback_lambdas else 1.0)),
                    step,
                )

            if cfg.learn_adaptive_curve_lambdas:
                self.writer.add_scalar(
                    "train/learnable_adaptive_curve_lambda1",
                    self.loss_adaptive_curve.lambda1.item(),
                    step,
                )
                self.writer.add_scalar(
                    "train/learnable_adaptive_curve_lambda2",
                    self.loss_adaptive_curve.lambda2.item(),
                    step,
                )
                self.writer.add_scalar(
                    "train/learnable_adaptive_curve_lambda3",
                    self.loss_adaptive_curve.lambda3.item(),
                    step,
                )

            if self.cfg.tb_save_image:
                self.writer.add_images(
                    "train/input_image_for_net",
                    input_image_for_net,
                    step,
                )
                self.writer.add_images(
                    "train/pixels",
                    pixels.permute(0, 3, 1, 2),
                    step,
                )

                self.writer.add_images(
                    "train/illumination_map",
                    illumination_map,
                    step,
                )

                self.writer.add_images(
                    "train/target_reflectance",
                    reflectance_map,
                    step,
                )

        return total_loss, input_image_for_net, illumination_map, reflectance_map

    def train(self, trial: optuna.Trial | None = None):
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank

        if world_rank == 0:
            with open(f"{cfg.result_dir}/cfg.yml", "w") as f:
                yaml.dump(vars(cfg), f)

        max_steps = cfg.max_steps
        init_step = 0

        schedulers: list[ExponentialLR | ChainedScheduler | CosineAnnealingLR] = [
            ExponentialLR(self.optimizers["means"], gamma=0.01 ** (1.0 / max_steps)),
            CosineAnnealingLR(self.illum_field_optimizer, T_max=max_steps, eta_min=0),
        ]

        if self.use_crn:
            schedulers.append(
                CosineAnnealingLR(
                    self.camera_response_optimizer, T_max=max_steps, eta_min=0
                )
            )


        trainloader = torch.utils.data.DataLoader(
            self.trainset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=1,
            persistent_workers=True,
            pin_memory=True,
        )
        trainloader_iter = iter(trainloader)

        global_tic = time.time()

        if world_rank == 0:
            pbar = tqdm.tqdm(range(init_step, max_steps))
        else:
            pbar = range(init_step, max_steps)

        for step in pbar:
            if cfg.retinex3d_freeze_step >= 0 and step == cfg.retinex3d_freeze_step:


                if self.use_crn:
                    for param in self.camera_response_net.parameters():
                        param.requires_grad = False


                for param in self.appearance_embeds.parameters():
                    param.requires_grad = False

                for param in self.illumination_field.parameters():
                    param.requires_grad = False

            try:
                data = next(trainloader_iter)
            except StopIteration:
                trainloader_iter = iter(trainloader)
                data = next(trainloader_iter)

            sh_degree_to_use = min(
                step // cfg.sh_degree_interval, cfg.sh_degree
            )

            with (torch.autocast(enabled=False, device_type=device)):
                camtoworlds = data["camtoworld"].to(device)
                Ks = data["K"].to(device)

                image_ids = data["image_id"].to(device)
                pixels = data["image"].to(device) / 255.0
                height, width = pixels.shape[1:3]
                base_reflectance_sh = torch.cat(
                    [self.splats["sh0"], self.splats["shN"]], 1
                )
                intrinsic_maps, _, info = rasterize_intrinsics2(
                    means=self.splats["means"],
                    quats=self.splats["quats"],
                    scales=torch.exp(self.splats["scales"]),
                    opacities=torch.sigmoid(self.splats["opacities"]),
                    base_reflectance_sh=base_reflectance_sh,
                    viewmats=torch.linalg.inv(camtoworlds.float()),
                    Ks=Ks,
                    width=width,
                    height=height,
                    sh_degree=sh_degree_to_use,
                    illumination_field=self.illumination_field,
                    local_exposure_field=None,
                    local_exposure_image_ids=None,
                    use_local_exposure=False,
                )
                scene_lit_color_map = intrinsic_maps["rgb"]
                pixels = torch.clamp(pixels, 0.0, 1.0)
                info["means2d"].retain_grad()

                retinex_loss, _, gt_illumination_map, gt_reflectance_target = self.retinex_train_step(
                    images_ids=image_ids,
                    pixels=pixels,
                    step=step,
                )

                if self.use_crn:
                    appearance_embedding = self.appearance_embeds(image_ids)
                    c, _ = self.camera_response_net(appearance_embedding)
                else:
                    c = torch.ones(
                        scene_lit_color_map.shape[0],
                        3,
                        device=scene_lit_color_map.device,
                        dtype=scene_lit_color_map.dtype,
                    )

                final_color_map_no_comp = (
                        c[:, None, None, :] * scene_lit_color_map

                )

                illumination_raw = intrinsic_maps["illumination"]
                illumination_abs = torch.clamp(
                    illumination_raw * c[:, None, None, :],
                    0.0,
                    4.0,
                )

                local_exposure_ramp = self.get_local_exposure_ramp(step)

                illum_relative = self.make_relative_illumination_map(illumination_abs)

                local_exposure_loss = torch.zeros((), device=device)
                local_comp_gain = torch.ones_like(illumination_abs[..., :1])
                local_log_gain = torch.zeros_like(illumination_abs[..., :1])
                relative_guidance = torch.ones_like(illumination_abs[..., :1])
                guided_log_gain = torch.zeros_like(illumination_abs[..., :1])

                if self.use_local_exposure and local_exposure_ramp > 0.0:
                    _, local_log_gain = self.local_exposure_field(
                        image_ids.long().to(device),
                        height=height,
                        width=width,
                    )
                    local_log_gain = local_log_gain.to(
                        device=illumination_abs.device,
                        dtype=illumination_abs.dtype,
                    )

                    relative_guidance = self.make_relative_guidance_map(
                        illum_relative,
                        out_ch=local_log_gain.shape[-1],
                    ).detach()

                    guided_log_gain = local_log_gain

                    comp_log = local_exposure_ramp * guided_log_gain
                    comp_log = torch.clamp(
                        comp_log,
                        -self.local_exposure_max_log_gain,
                        self.local_exposure_max_log_gain,
                    )

                    local_comp_gain = torch.exp(comp_log)
                    loss_local_small = local_log_gain.abs().mean()
                    loss_local_tv = self.local_compensation_tv_loss(local_log_gain)
                    loss_local_outside = (
                        (1.0 - relative_guidance) * local_log_gain.abs()
                    ).mean()
                    loss_local_guidance = -(
                        relative_guidance * local_log_gain
                    ).mean()
                    loss_local_negative = (
                        relative_guidance * F.relu(-local_log_gain)
                    ).mean()

                    local_exposure_loss = local_exposure_ramp * (
                        self.lambda_local_comp_small * loss_local_small
                        + self.lambda_local_comp_tv * loss_local_tv
                        + self.lambda_local_comp_outside * loss_local_outside
                        + self.lambda_local_comp_guidance * loss_local_guidance
                        + self.lambda_local_comp_negative * loss_local_negative
                    )

                illumination_final = torch.clamp(
                    illumination_abs * local_comp_gain,
                    0.05,
                    4.0,
                )
                final_color_map = final_color_map_no_comp * local_comp_gain
                colors_low = torch.clamp(final_color_map, 0.0, 1.0)

                if self.use_relative_illumination:
                    illum_map = illum_relative
                else:
                    illum_map = illumination_final
                reflectance_from_div = pixels / illum_map.detach().clamp(
                    min=self.relative_illumination_min
                )
                reflectance_from_div = torch.nan_to_num(
                    reflectance_from_div,
                    nan=0.0,
                    posinf=1.0,
                    neginf=0.0,
                )
                reflectance_from_div = torch.clamp(reflectance_from_div, 0.0, 1.0)

                illum_map_for_loss = illum_map.permute(0, 3, 1, 2)
                final_color_map_for_loss = final_color_map.permute(0, 3, 1, 2)
                gt_illumination_map_permuted = gt_illumination_map.permute(0, 2, 3, 1)

                recon_from_2d = illum_map * gt_reflectance_target.permute(0, 2, 3, 1)
                recon_from_2d = torch.clamp(recon_from_2d, 0.0, 1.0)

                loss_reconstruct_low = F.l1_loss(recon_from_2d, pixels)

                ssim_loss_low = 1.0 - self.ssim(
                    recon_from_2d.permute(0, 3, 1, 2),
                    pixels.permute(0, 3, 1, 2),
                )
                low_loss = (1.0 - cfg.ssim_lambda) * loss_reconstruct_low + cfg.ssim_lambda * ssim_loss_low
                loss_reconstruct_enh = F.l1_loss(illum_map, gt_illumination_map_permuted)
                ssim_loss_enh = 1.0 - self.ssim(
                    illum_map.permute(0, 3, 1, 2),
                    gt_illumination_map_permuted.permute(0, 3, 1, 2),
                )
                enh_loss = (1.0 - cfg.ssim_lambda) * loss_reconstruct_enh + cfg.ssim_lambda * ssim_loss_enh
                loss_2d_raw = (
                        cfg.lambda_low * low_loss
                        + (1.0 - cfg.lambda_low) * enh_loss
                        + retinex_loss * (cfg.lambda_illumination if step < cfg.freeze_step else 0.0)
                )
                retinex2d_loss_weight = self.get_retinex2d_loss_weight(step)
                loss_2d = loss_2d_raw * retinex2d_loss_weight
                loss_reconstruct_low = F.l1_loss(colors_low, pixels)
                ssim_loss_low = 1.0 - self.ssim(colors_low.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2))
                loss_3d = (1.0 - cfg.ssim_lambda) * loss_reconstruct_low + cfg.ssim_lambda * ssim_loss_low
                loss_3d = loss_3d + local_exposure_loss

                depth_loss_value = torch.zeros((), device=device)
                if cfg.depth_loss and step>= cfg.depth_loss_minstep:
                    if "points" in data and "depths" in data:
                        depth_loss_value = self.compute_sparse_depth_loss(
                            intrinsic_maps=intrinsic_maps,
                            camtoworlds=camtoworlds,
                            sparse_points=data["points"],
                            sparse_depths=data["depths"],
                            height=height,
                            width=width,
                        )
                        weight1 =pow(0.1,1-(step-cfg.depth_loss_minstep)/5000)
                        weight = min(1,weight1)
                        loss_3d = loss_3d + cfg.depth_lambda * depth_loss_value*weight
                    elif world_rank == 0 and not getattr(self, "_warned_no_depth_data", False):
                        print("[DepthLoss Warning] --depth-loss is enabled, but batch has no data['points']/data['depths'].")
                        self._warned_no_depth_data = True

                if cfg.lambda_illum_smoothness > 0:
                    with torch.no_grad():
                        rand_points = (
                                              torch.rand(4096, 3, device=device) * 2 - 1
                                      ) * self.scene_scale
                        perturbation = (torch.rand_like(rand_points) - 0.5) * 2e-3
                        perturbed_points = rand_points + perturbation

                    color_A, color_b = self.illumination_field(rand_points)
                    color_A_perturbed, color_b_perturbed = self.illumination_field(
                        perturbed_points
                    )

                    loss_A_smooth = (
                        (color_A - color_A_perturbed).norm(dim=(-1)).mean()
                    )
                    loss_b_smooth = (
                        (color_b - color_b_perturbed).norm(dim=-1).mean()
                    )
                    loss_illum_smoothness = loss_A_smooth + loss_b_smooth

                    loss_3d += cfg.lambda_illum_smoothness * loss_illum_smoothness

                if cfg.lambda_exclusion > 0.0:
                    if (
                            final_color_map_for_loss.shape[2] > 3
                            and final_color_map_for_loss.shape[3] > 3
                    ):
                        loss_exclusion = self.exclusion_loss(
                            final_color_map_for_loss, illum_map_for_loss
                        )
                        loss_3d += cfg.lambda_exclusion * loss_exclusion

                if cfg.lambda_tv_loss > 0.0:
                    loss_illum_tv = self.loss_tv(illum_map_for_loss)
                    loss_3d += cfg.lambda_tv_loss * loss_illum_tv

                if cfg.lambda_shn_reg > 0.0:
                    loss_shn_reg = self.splats["shN"].pow(2).mean()
                    loss_3d += cfg.lambda_shn_reg * loss_shn_reg

                if cfg.uncertainty_weighting:
                    loss = self.awl(loss_2d, loss_3d)
                else:
                    loss = loss_2d * cfg.lambda_2d + loss_3d * cfg.lambda_3d

                if cfg.opacity_reg > 0.0:
                    loss += (
                            cfg.opacity_reg
                            * torch.abs(torch.sigmoid(self.splats["opacities"])).mean()
                    )

                if cfg.scale_reg > 0.0:
                    loss += (
                            cfg.scale_reg
                            * torch.abs(torch.exp(self.splats["scales"])).mean()
                    )

                self.cfg.strategy.step_pre_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                )


            self.scaler.scale(loss).backward()
            if world_rank == 0:
                desc_parts = [
                    f"loss={loss.item():.3f}",
                    f"retinex_loss={retinex_loss.item():.3f}",
                    f"sh_deg={sh_degree_to_use}",
                    f"relI={int(self.use_relative_illumination)}",
                ]
                pbar.set_description("| ".join(desc_parts))

            if world_rank == 0 and cfg.tb_every > 0 and step % cfg.tb_every == 0:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                self.writer.add_scalar("train/loss", loss.item(), step)
                self.writer.add_scalar("train/l1low", loss_reconstruct_low.item(), step)
                self.writer.add_scalar("train/ssim_low", ssim_loss_low.item(), step)
                self.writer.add_scalar("train/l1enh", loss_reconstruct_enh.item(), step)
                self.writer.add_scalar("train/ssim_enh", ssim_loss_enh.item(), step)
                self.writer.add_scalar("train/num_GS", len(self.splats["means"]), step)
                self.writer.add_scalar("train/mem", mem, step)
                if cfg.depth_loss:
                    self.writer.add_scalar("train/depth_loss", depth_loss_value.item(), step)
                    self.writer.add_scalar("train/depth_loss_weighted", (cfg.depth_lambda * depth_loss_value).item(), step)
                if cfg.tb_save_image:
                    with torch.no_grad():
                        self.writer.add_images(
                            "train/render_low",
                            colors_low.permute(0, 3, 1, 2),
                            step,
                        )
                        self.writer.add_images(
                            "train/render_rgb",
                            scene_lit_color_map.permute(0, 3, 1, 2),
                            step,
                        )
                        self.writer.add_images(
                            "train/render_illumination",
                            illum_map.permute(0, 3, 1, 2),
                            step,
                        )
                self.writer.flush()

            if step in [i - 1 for i in cfg.save_steps] or step == max_steps - 1:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                stats_save = {
                    "mem": mem,
                    "ellipse_time": time.time() - global_tic,
                    "num_GS": len(self.splats["means"]),
                }
                print("Step: ", step, stats_save)
                with open(
                        f"{self.stats_dir}/train_step{step:04d}_rank{self.world_rank}.json",
                        "w",
                ) as f:
                    json.dump(stats_save, f)

                data_save = {
                    "step": step,
                    "splats": self.splats.state_dict(),


                    "retinex_net": unwrap_ddp(self.retinex_net).state_dict(),


                    "illumination_field": unwrap_ddp(self.illumination_field).state_dict(),


                    "camera_response_net": unwrap_ddp(self.camera_response_net).state_dict(),


                    "appearance_embeds": unwrap_ddp(self.appearance_embeds).state_dict(),


                    "local_exposure_field": unwrap_ddp(self.local_exposure_field).state_dict(),


                    "use_relative_illumination": self.use_relative_illumination,
                    "use_local_exposure": self.use_local_exposure,
                }

                torch.save(
                    data_save, f"{self.ckpt_dir}/ckpt_{step}_rank{self.world_rank}.pt"
                )

            if (
                    step in [i - 1 for i in cfg.ply_steps] or step == max_steps - 1
            ) and cfg.save_ply:
                sh0_export = self.splats["sh0"]
                shN_export = self.splats["shN"]

                export_splats(
                    means=self.splats["means"],
                    scales=self.splats["scales"],
                    quats=self.splats["quats"],
                    opacities=self.splats["opacities"],
                    sh0=sh0_export,
                    shN=shN_export,
                    save_to=f"{self.ply_dir}/point_cloud_{step}.ply",
                )

            for optimizer in self.optimizers.values():

                self.scaler.step(optimizer)

            self.scaler.unscale_(self.retinex_optimiser)
            self.scaler.unscale_(self.illum_field_optimizer)
            self.scaler.unscale_(self.local_exposure_optimizer)


            torch.nn.utils.clip_grad_norm_(self.retinex_net.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(self.illumination_field.parameters(), max_norm=1.0)
            if self.use_crn:
                torch.nn.utils.clip_grad_norm_(self.camera_response_net.parameters(), max_norm=1.0)
            torch.nn.utils.clip_grad_norm_(self.local_exposure_field.parameters(), max_norm=1.0)
            if cfg.learnt_weighting:
                torch.nn.utils.clip_grad_norm_(self.lambda_predictor.parameters(), max_norm=1.0)

            self.scaler.step(self.retinex_optimiser)
            self.scaler.step(self.illum_field_optimizer)
            self.scaler.step(self.local_exposure_optimizer)
            self.scaler.step(self.appearance_embeds_optimizer)
            if self.use_crn:
                self.scaler.step(self.camera_response_optimizer)

            self.scaler.update()


            for optimizer in self.optimizers.values():
                optimizer.zero_grad()

            self.retinex_optimiser.zero_grad()
            self.illum_field_optimizer.zero_grad()
            self.local_exposure_optimizer.zero_grad()
            self.appearance_embeds_optimizer.zero_grad()
            if self.use_crn:
                self.camera_response_optimizer.zero_grad()

            for scheduler in schedulers:
                scheduler.step()

            if isinstance(self.cfg.strategy, DefaultStrategy):
                self.cfg.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                )
            elif isinstance(self.cfg.strategy, MCMCStrategy):
                self.cfg.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                    lr=schedulers[0].get_last_lr()[0],
                )

            if step in [i - 1 for i in cfg.eval_steps]:
                if self.world_size > 1:
                    torch.cuda.synchronize()
                    torch.distributed.barrier()


                if bool(getattr(cfg, "eval_render_train_and_test", True)):
                    self.eval(step, "train")

                    if self.world_size > 1:
                        torch.cuda.synchronize()
                        torch.distributed.barrier()

                self.eval(step, "test")

                if self.world_size > 1:
                    torch.cuda.synchronize()
                    torch.distributed.barrier()

                if trial is not None:

                    with open(f"{self.stats_dir}/val_step{step:04d}.json") as f:
                        s = json.load(f)

                    current_ssim = s.get("ssim", 0)
                    trial.report(current_ssim, step)

                    if trial.should_prune():
                        raise optuna.exceptions.TrialPruned()

            if step in [i - 1 for i in cfg.eval_steps] and not cfg.disable_video:
                if self.world_size > 1:
                    torch.cuda.synchronize()
                    torch.distributed.barrier()

                self.render_traj(step)

                if self.world_size > 1:
                    torch.cuda.synchronize()
                    torch.distributed.barrier()

    @torch.no_grad()
    def fit_eval_affine_rgb_to_gt(self, src_bhwc: Tensor, tgt_bhwc: Tensor):
        src = torch.clamp(src_bhwc.detach(), 0.0, 1.0)
        tgt = torch.clamp(tgt_bhwc.detach(), 0.0, 1.0)

        if src.ndim != 4 or tgt.ndim != 4:
            raise ValueError(
                f"fit_eval_affine_rgb_to_gt expects BHWC tensors, got {src.shape}, {tgt.shape}"
            )

        if src.shape[0] != 1 or tgt.shape[0] != 1:
            raise ValueError(
                f"fit_eval_affine_rgb_to_gt currently expects batch=1, got {src.shape}, {tgt.shape}"
            )

        if src.shape[1:3] != tgt.shape[1:3]:
            src_chw = src.permute(0, 3, 1, 2)
            src_chw = F.interpolate(
                src_chw,
                size=tgt.shape[1:3],
                mode="bilinear",
                align_corners=False,
            )
            src = src_chw.permute(0, 2, 3, 1)

        x = src.reshape(-1, 3)
        y = tgt.reshape(-1, 3)

        valid = (
            torch.isfinite(x).all(dim=1)
            & torch.isfinite(y).all(dim=1)
            & (x.max(dim=1).values > 0.01)
            & (y.max(dim=1).values > 0.01)
            & (x.max(dim=1).values < 0.995)
            & (y.max(dim=1).values < 0.995)
        )

        x_valid = x[valid]
        y_valid = y[valid]

        min_pixels = 64
        if x_valid.shape[0] < min_pixels:
            return src, {
                "mode": "affine_rgb",
                "valid_pixels": int(x_valid.shape[0]),
                "fit_pixels": 0,
                "fallback": True,
            }

        max_fit_pixels = int(os.environ.get("EVAL_AFFINE_MAX_PIXELS", "50000"))
        if x_valid.shape[0] > max_fit_pixels:
            idx = torch.linspace(
                0,
                x_valid.shape[0] - 1,
                max_fit_pixels,
                device=x_valid.device,
            ).long()
            x_fit = x_valid[idx]
            y_fit = y_valid[idx]
        else:
            x_fit = x_valid
            y_fit = y_valid

        ones = torch.ones((x_fit.shape[0], 1), device=x_fit.device, dtype=x_fit.dtype)
        A = torch.cat([x_fit, ones], dim=1)

        a_list = []
        b_list = []
        styled_channels = []
        for c in range(3):
            Ac = torch.stack([x_fit[:, c], torch.ones_like(x_fit[:, c])], dim=1)
            yc = y_fit[:, c:c + 1]
            sol = torch.linalg.lstsq(Ac, yc).solution.squeeze(-1)
            a = torch.clamp(sol[0], -20.0, 20.0)
            b = torch.clamp(sol[1], -2.0, 2.0)
            a_list.append(a)
            b_list.append(b)
            styled_channels.append(src[..., c] * a + b)

        a_rgb = torch.stack(a_list)
        b_rgb = torch.stack(b_list)

        styled = torch.stack(styled_channels, dim=-1)
        styled = torch.clamp(styled, 0.0, 1.0)

        info = {
            "mode": "affine_rgb",
            "valid_pixels": int(x_valid.shape[0]),
            "fit_pixels": int(x_fit.shape[0]),
            "fallback": False,
            "a_rgb": [float(v) for v in a_rgb.detach().cpu().tolist()],
            "b_rgb": [float(v) for v in b_rgb.detach().cpu().tolist()],
        }
        return styled, info

    def _prepare_eval_render_dirs(self, stage: str, step: int):
        split_name = "train" if stage == "train" else "test"
        split_root = self.render_train_dir if split_name == "train" else self.render_test_dir
        step_root = split_root / f"step_{int(step):06d}"
        dirs = {
            "root": step_root,
            "gt": step_root / "gt",
            "render": step_root / "render",
            "enh": step_root / "enh",
            "illumination": step_root / "illumination",
        }
        for key, path in dirs.items():
            if key != "root":
                path.mkdir(exist_ok=True, parents=True)
        step_root.mkdir(exist_ok=True, parents=True)
        return split_name, dirs

    def _eval_name_variants(self, name: str) -> set[str]:
        name = str(name).strip().replace("\\", "/").lstrip("./")
        base = os.path.basename(name)
        stem = os.path.splitext(base)[0]
        return {name, base, stem}


    def _build_eval_pair_maps(self):
        if hasattr(self, "_eval_mixed_to_gt") and hasattr(self, "_eval_gt_to_mixed"):
            return self._eval_mixed_to_gt, self._eval_gt_to_mixed

        data_root = Path(self.cfg.data_dir)
        mixed_txt = data_root / "MIXED.txt"
        gt_txt = data_root / "GT.txt"

        if not mixed_txt.exists() or not gt_txt.exists():
            raise FileNotFoundError(
                f"Need both MIXED.txt and GT.txt under {data_root} for paired evaluation."
            )

        mixed_names = [
            line.strip()
            for line in mixed_txt.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        gt_names = [
            line.strip()
            for line in gt_txt.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        if len(mixed_names) != len(gt_names):
            raise ValueError(
                "MIXED.txt and GT.txt must have the same number of entries: "
                f"MIXED={len(mixed_names)}, GT={len(gt_names)}"
            )

        mixed_to_gt = {}
        gt_to_mixed = {}

        for mixed_name, gt_name in zip(mixed_names, gt_names):
            for key in self._eval_name_variants(mixed_name):
                mixed_to_gt[key] = gt_name
            for key in self._eval_name_variants(gt_name):
                gt_to_mixed[key] = mixed_name

        self._eval_mixed_to_gt = mixed_to_gt
        self._eval_gt_to_mixed = gt_to_mixed
        return mixed_to_gt, gt_to_mixed


    def _find_parser_image_index(self, image_name: str) -> int:
        if not hasattr(self, "_eval_parser_name_to_index"):
            lookup = {}
            for idx, parser_name in enumerate(self.parser.image_names):
                for key in self._eval_name_variants(parser_name):
                    lookup.setdefault(key, idx)
            self._eval_parser_name_to_index = lookup

        for key in self._eval_name_variants(image_name):
            if key in self._eval_parser_name_to_index:
                return self._eval_parser_name_to_index[key]

        raise FileNotFoundError(
            f"Cannot find image {image_name!r} in Parser image list. "
            f"Expected it to be discoverable from data_dir/images."
        )


    def _load_eval_image_from_parser(
        self,
        image_name: str,
        height: int,
        width: int,
    ) -> Tensor:
        index = self._find_parser_image_index(image_name)

        image = imageio.imread(self.parser.image_paths[index])[..., :3]

        camera_id = self.parser.camera_ids[index]
        params = self.parser.params_dict[camera_id]

        if len(params) > 0:
            mapx = self.parser.mapx_dict[camera_id]
            mapy = self.parser.mapy_dict[camera_id]
            image = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR)
            x, y, w, h = self.parser.roi_undist_dict[camera_id]
            image = image[y:y + h, x:x + w]

        image = np.asarray(image)
        if image.ndim == 2:
            image = np.repeat(image[..., None], 3, axis=-1)
        if image.shape[-1] > 3:
            image = image[..., :3]

        if np.issubdtype(image.dtype, np.integer):
            image = image.astype(np.float32) / float(np.iinfo(image.dtype).max)
        else:
            image = image.astype(np.float32)
            if np.nanmax(image) > 1.5:
                image = image / 255.0

        image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)

        ref = torch.from_numpy(np.ascontiguousarray(image)).to(
            device=self.device,
            dtype=torch.float32,
        )[None]

        if ref.shape[1] != height or ref.shape[2] != width:
            ref = F.interpolate(
                ref.permute(0, 3, 1, 2),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).permute(0, 2, 3, 1)

        return torch.clamp(ref, 0.0, 1.0)


    def _load_eval_reference_pair(
        self,
        split_name: str,
        image_name: str,
        height: int,
        width: int,
        current_pixels: Tensor,
    ):
        mixed_to_gt, gt_to_mixed = self._build_eval_pair_maps()

        if split_name == "train":
            mixed_name = image_name
            gt_name = None
            for key in self._eval_name_variants(image_name):
                if key in mixed_to_gt:
                    gt_name = mixed_to_gt[key]
                    break
            if gt_name is None:
                raise KeyError(
                    f"Cannot find GT pair for train MIXED image {image_name!r}."
                )

            mixed_reference = current_pixels
            gt_reference = self._load_eval_image_from_parser(
                gt_name, height, width
            )

        else:
            gt_name = image_name
            mixed_name = None
            for key in self._eval_name_variants(image_name):
                if key in gt_to_mixed:
                    mixed_name = gt_to_mixed[key]
                    break
            if mixed_name is None:
                raise KeyError(
                    f"Cannot find MIXED pair for test GT image {image_name!r}."
                )

            gt_reference = current_pixels
            mixed_reference = self._load_eval_image_from_parser(
                mixed_name, height, width
            )

        return gt_reference, mixed_reference, gt_name, mixed_name

    @torch.no_grad()
    def eval(self, step: int, stage: str = "test"):
        print(f"Running evaluation for step {step} on '{stage}' set...")
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank

        if stage not in {"train", "test", "val"}:
            raise ValueError(
                f"Unsupported eval stage={stage!r}; expected 'train', 'test', or 'val'."
            )

        is_test_split = stage in {"test", "val"}
        dataset = self.train_evalset if stage == "train" else self.valset
        split_name = "test" if is_test_split else "train"

        save_eval_images = bool(
            getattr(cfg, "eval_save_complete_suite", True) or cfg.save_images
        )
        output_render = bool(getattr(cfg, "eval_output_render", True))
        output_enh = bool(getattr(cfg, "eval_output_enh", True))
        if not output_render and not output_enh:
            output_render = True

        eval_dirs = None
        if world_rank == 0 and save_eval_images:
            split_name, eval_dirs = self._prepare_eval_render_dirs(stage=stage, step=step)
            print(
                f"[EvalOutput] {stage} -> split={split_name}; "
                f"saving outputs to {eval_dirs['root']}"
            )

        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            persistent_workers=False,
            pin_memory=True,
        )

        ellipse_time_total = 0
        metrics = defaultdict(list)

        def metric_once(metric_obj, pred, target):
            metric_obj.reset()
            value = metric_obj(pred, target).detach()
            metric_obj.reset()
            return value

        for i, data in enumerate(tqdm.tqdm(dataloader, desc=f"Eval {stage}")):
            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            image_ids = data["image_id"].to(device) if "image_id" in data else None
            pixels = torch.clamp(data["image"].to(device) / 255.0, 0.0, 1.0)
            height, width = pixels.shape[1:3]

            render, _, _ = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
            )
            render = torch.clamp(render[..., :3], 0.0, 1.0)

            torch.cuda.synchronize()
            tic = time.time()

            base_reflectance_sh = torch.cat(
                [self.splats["sh0"], self.splats["shN"]], dim=1
            )
            intrinsic_maps, _, _ = rasterize_intrinsics2(
                means=self.splats["means"],
                quats=self.splats["quats"],
                scales=torch.exp(self.splats["scales"]),
                opacities=torch.sigmoid(self.splats["opacities"]),
                base_reflectance_sh=base_reflectance_sh,
                viewmats=torch.linalg.inv(camtoworlds.float()),
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                illumination_field=self.illumination_field,
                local_exposure_field=None,
                local_exposure_image_ids=None,
                use_local_exposure=False,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
            )

            scene_lit_color_map = torch.clamp(intrinsic_maps["rgb"], 0.0, 1.0)
            illumination_raw = intrinsic_maps["illumination"]

            if is_test_split or not self.use_crn:
                c = torch.ones(
                    scene_lit_color_map.shape[0],
                    3,
                    device=scene_lit_color_map.device,
                    dtype=scene_lit_color_map.dtype,
                )
                final_color_map_no_comp = scene_lit_color_map
            elif image_ids is not None and self.appearance_embeds is not None:
                appearance_embedding = self.appearance_embeds(image_ids)
                c, _ = self.camera_response_net(appearance_embedding)
                final_color_map_no_comp = c[:, None, None, :] * scene_lit_color_map
            else:
                c = torch.ones(
                    scene_lit_color_map.shape[0],
                    3,
                    device=scene_lit_color_map.device,
                    dtype=scene_lit_color_map.dtype,
                )
                final_color_map_no_comp = scene_lit_color_map

            illumination_abs = torch.clamp(
                illumination_raw * c[:, None, None, :], 0.0, 4.0
            )
            illum_relative = self.make_relative_illumination_map(illumination_abs)
            illumination_final = torch.clamp(illumination_abs, 0.05, 4.0)
            illum_used = illum_relative if self.use_relative_illumination else illumination_final

            final_color_map = final_color_map_no_comp
            enh = final_color_map / illum_used.detach().clamp(
                min=self.relative_illumination_min
            )
            enh = torch.nan_to_num(enh, nan=0.0, posinf=1.0, neginf=0.0)
            enh = torch.clamp(enh, 0.0, 1.0)

            illum_np = illum_used.squeeze(0).detach().cpu().numpy()
            illum_np = np.nan_to_num(illum_np, nan=0.0, posinf=4.0, neginf=0.0)
            illum_vis = illum_np
            if illum_vis.max() > 1.0:
                illum_vis = illum_vis / max(float(illum_vis.max()), 1e-8)
            illum_vis = np.clip(illum_vis * 255.0, 0, 255).astype(np.uint8)

            torch.cuda.synchronize()
            ellipse_time_total += max(time.time() - tic, 1e-10)

            if "image_name" in data:
                orig_name = str(data["image_name"][0])
            else:
                orig_name = f"{i:04d}.png"

            gt_reference, mixed_reference, _, _ = self._load_eval_reference_pair(
                split_name=split_name,
                image_name=orig_name,
                height=height,
                width=width,
                current_pixels=pixels,
            )

            if world_rank == 0 and save_eval_images:
                if eval_dirs is None:
                    split_name, eval_dirs = self._prepare_eval_render_dirs(stage=stage, step=step)

                orig_stem = os.path.splitext(orig_name)[0]
                orig_stem = orig_stem.replace("/", "_").replace("\\", "_")
                file_prefix = f"{i:04d}_{orig_stem}"

                gt_np = np.clip(
                    gt_reference.squeeze(0).detach().cpu().numpy() * 255.0,
                    0,
                    255,
                ).astype(np.uint8)
                imageio.imwrite(str(eval_dirs["gt"] / f"{file_prefix}_gt.png"), gt_np)

                imageio.imwrite(
                    str(eval_dirs["illumination"] / f"{file_prefix}_illumination.png"),
                    illum_vis,
                )

                if output_render:
                    render_np = np.clip(
                        render.squeeze(0).detach().cpu().numpy() * 255.0,
                        0,
                        255,
                    ).astype(np.uint8)
                    imageio.imwrite(
                        str(eval_dirs["render"] / f"{file_prefix}_render.png"),
                        render_np,
                    )

                if output_enh:
                    enh_np = np.clip(
                        enh.squeeze(0).detach().cpu().numpy() * 255.0,
                        0,
                        255,
                    ).astype(np.uint8)
                    imageio.imwrite(
                        str(eval_dirs["enh"] / f"{file_prefix}_enh.png"),
                        enh_np,
                    )

            gt_p = gt_reference.permute(0, 3, 1, 2)

            if output_enh:
                enh_p = enh.permute(0, 3, 1, 2)
                enh_lpips = metric_once(self.lpips, enh_p, gt_p)
                enh_ssim = metric_once(self.ssim, enh_p, gt_p)
                enh_psnr = metric_once(self.psnr, enh_p, gt_p)

                metrics["enh_lpips"].append(enh_lpips)
                metrics["enh_ssim"].append(enh_ssim)
                metrics["enh_psnr"].append(enh_psnr)

                metrics["lpips"].append(enh_lpips)
                metrics["ssim"].append(enh_ssim)
                metrics["psnr"].append(enh_psnr)

            if output_render:
                render_p = render.permute(0, 3, 1, 2)
                metrics["render_lpips"].append(metric_once(self.lpips, render_p, gt_p))
                metrics["render_ssim"].append(metric_once(self.ssim, render_p, gt_p))
                metrics["render_psnr"].append(metric_once(self.psnr, render_p, gt_p))
        if world_rank == 0:
            avg_ellipse_time = ellipse_time_total / len(dataloader) if len(dataloader) > 0 else 0

            stats_eval = {}
            for k, v_list in metrics.items():
                if v_list:
                    stats_eval[k] = torch.stack(v_list).mean().item()
                else:
                    stats_eval[k] = 0

            stats_eval.update(
                {
                    "ellipse_time": avg_ellipse_time,
                    "num_GS": len(self.splats["means"]),
                    "total_time": time.time() - self.start_time,
                }
            )

            print_parts_eval = []
            if output_enh:
                print_parts_eval.extend([
                    f"ENH->GT PSNR: {stats_eval.get('enh_psnr', 0):.3f}",
                    f"SSIM: {stats_eval.get('enh_ssim', 0):.4f}",
                    f"LPIPS: {stats_eval.get('enh_lpips', 0):.3f}",
                ])
            if output_render:
                print_parts_eval.extend([
                    f"RENDER->GT PSNR: {stats_eval.get('render_psnr', 0):.3f}",
                    f"SSIM: {stats_eval.get('render_ssim', 0):.4f}",
                    f"LPIPS: {stats_eval.get('render_lpips', 0):.3f}",
                ])
            print_parts_eval.extend([
                f"Time: {stats_eval.get('ellipse_time', 0):.3f}s/image",
                f"GS: {stats_eval.get('num_GS', 0)}",
            ])
            print(f"Eval {split_name} Step {step}: " + " | ".join(print_parts_eval))

            raw_metrics = {}
            for k, v_list in metrics.items():
                raw_metrics[k] = [v.item() for v in v_list] if v_list else []

            stats_stage = "test" if is_test_split else "train"
            with open(f"{self.stats_dir}/{stats_stage}_step{step:04d}.json", "w") as f:
                json.dump(stats_eval, f)
            with open(f"{self.stats_dir}/{stats_stage}_raw_step{step:04d}.json", "w") as f:
                json.dump(raw_metrics, f)

            if is_test_split:
                with open(f"{self.stats_dir}/val_step{step:04d}.json", "w") as f:
                    json.dump(stats_eval, f)
                with open(f"{self.stats_dir}/val_raw_step{step:04d}.json", "w") as f:
                    json.dump(raw_metrics, f)

            for k_stat, v_stat in stats_eval.items():
                if isinstance(v_stat, (int, float, np.integer, np.floating)):
                    self.writer.add_scalar(f"{stats_stage}/{k_stat}", float(v_stat), step)
            self.writer.flush()

    @torch.no_grad()
    def render_traj(self, step: int):
        if self.cfg.disable_video:
            return
        if self.world_rank != 0:
            return

        print(f"Running trajectory rendering for step {step}...")
        cfg = self.cfg
        device = self.device

        camtoworlds_all_np = self.parser.camtoworlds
        if not len(camtoworlds_all_np):
            print("No camera poses found for trajectory rendering. Skipping.")
            return

        if cfg.render_traj_path == "interp":
            camtoworlds_all_np = generate_interpolated_path(camtoworlds_all_np, 1)
        elif cfg.render_traj_path == "ellipse":
            height_mean = camtoworlds_all_np[:, 2, 3].mean()
            camtoworlds_all_np = generate_ellipse_path_z(
                camtoworlds_all_np, height=height_mean
            )
        elif cfg.render_traj_path == "spiral":
            camtoworlds_all_np = generate_spiral_path(
                camtoworlds_all_np,
                bounds=self.parser.bounds * self.scene_scale,
                spiral_scale_r=self.parser.extconf.get("spiral_radius_scale", 0.5),
            )
        else:
            raise ValueError(
                f"Render trajectory type not supported: {cfg.render_traj_path}"
            )

        camtoworlds_all_np = np.concatenate(
            [
                camtoworlds_all_np,
                np.repeat(
                    np.array([[[0.0, 0.0, 0.0, 1.0]]]), len(camtoworlds_all_np), axis=0
                ),
            ],
            axis=1,
        )

        camtoworlds_all_torch = torch.from_numpy(camtoworlds_all_np).float().to(device)

        first_val_cam_key = (
            list(self.parser.Ks_dict.keys())[0] if self.parser.Ks_dict else None
        )
        if not first_val_cam_key:
            print("No camera intrinsics found for trajectory rendering. Skipping.")
            return

        K_traj = (
            torch.from_numpy(self.parser.Ks_dict[first_val_cam_key]).float().to(device)
        )
        width_traj, height_traj = self.parser.imsize_dict[first_val_cam_key]

        video_dir = f"{cfg.result_dir}/videos"
        os.makedirs(video_dir, exist_ok=True)
        video_path = f"{video_dir}/traj_{step}.mp4"
        video_writer = imageio.get_writer(video_path, fps=30)

        for i in tqdm.trange(len(camtoworlds_all_torch), desc="Rendering trajectory"):
            cam_c2w = camtoworlds_all_torch[i : i + 1]
            cam_K = K_traj[None]

            out = self.rasterize_splats(
                camtoworlds=cam_c2w,
                Ks=cam_K,
                width=width_traj,
                height=height_traj,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                render_mode="RGB+ED",
            )

            renders_traj, _, _ = out

            colors_traj = torch.clamp(renders_traj[..., 0:3], 0.0, 1.0)
            depths_traj = renders_traj[..., 3:4]
            depths_traj_norm = (depths_traj - depths_traj.min()) / (
                    depths_traj.max() - depths_traj.min() + 1e-10
            )

            canvas_traj_list = [colors_traj, depths_traj_norm.repeat(1, 1, 1, 3)]
            canvas_traj = torch.cat(canvas_traj_list, dim=2).squeeze(0).cpu().numpy()
            canvas_traj_uint8 = (canvas_traj * 255).astype(np.uint8)
            video_writer.append_data(canvas_traj_uint8)

        video_writer.close()
        print(f"Video saved to {video_path}")

        self.writer.flush()

    @torch.no_grad()
    def eval_retinex(self):
        device = self.device
        world_rank = self.world_rank

        train_dataset_multiexposure = Dataset(self.parser)
        train_dataset_multiexposure.is_val = False

        train_dataset_groundtruth = Dataset(self.parser)
        train_dataset_groundtruth.is_val = True

        trainloader_multiexposure = torch.utils.data.DataLoader(
            train_dataset_multiexposure,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=1,
            pin_memory=True,
            persistent_workers=False,
        )


        trainloader_groundtruth = torch.utils.data.DataLoader(
            train_dataset_groundtruth,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            num_workers=1,
            pin_memory=True,
            persistent_workers=False,
        )

        metrics = defaultdict(list)

        progress_bar = tqdm.tqdm(
            zip(trainloader_multiexposure, trainloader_groundtruth),
            desc="Evaluating Sophisticated Retinex",
            total=len(trainloader_multiexposure)
        )

        for i, (data_multiexposure, data_groundtruth) in enumerate(progress_bar):
            pixels_multiexposure = data_multiexposure["image"].to(device) / 255.0
            image_ids = data_multiexposure["image_id"].to(device)

            pixels_groundtruth = data_groundtruth["image"].to(device) / 255.0

            retinex_embedding = self.appearance_embeds(image_ids)

            (
                _,
                _,
                reflectance_output,
            ) = self.get_retinex_output(pixels=pixels_multiexposure, retinex_embedding=retinex_embedding)

            pixels_groundtruth_chw = pixels_groundtruth.permute(0, 3, 1, 2)

            reflectance_output = torch.clamp(reflectance_output, 0.0, 1.0)
            pixels_groundtruth_chw = torch.clamp(pixels_groundtruth_chw, 0.0, 1.0)

            if self.cfg.tb_save_image and world_rank == 0 and i % 20 == 0:
                self.writer.add_images(
                    "retinex_net_eval/01_Input_MultiExposure",
                    pixels_multiexposure.permute(0, 3, 1, 2),
                    i,
                )
                self.writer.add_images(
                    "retinex_net_eval/02_Output_Reflectance",
                    reflectance_output,
                    i,
                )
                self.writer.add_images(
                    "retinex_net_eval/03_Ground_Truth",
                    pixels_groundtruth_chw,
                    i
                )

            metrics["psnr"].append(self.psnr(reflectance_output, pixels_groundtruth_chw))
            metrics["ssim"].append(self.ssim(reflectance_output, pixels_groundtruth_chw))
            metrics["lpips"].append(self.lpips(reflectance_output, pixels_groundtruth_chw))

        if world_rank == 0:
            stats_eval = {}
            for k, v_list in metrics.items():
                if v_list:
                    stats_eval[k] = torch.stack(v_list).mean().item()
                else:
                    stats_eval[k] = 0

            print(f"Retinex Eval Results: PSNR={stats_eval.get('psnr', 0):.4f}, SSIM={stats_eval.get('ssim', 0):.4f}, LPIPS={stats_eval.get('lpips', 0):.4f}")

        return stats_eval.get("psnr", 0), stats_eval.get("ssim", 0), stats_eval.get("lpips", 0)

def main(local_rank: int, world_rank, world_size: int, cfg_param: Config):
    if world_size > 1 and not cfg_param.disable_viewer:
        cfg_param.disable_viewer = True
        if world_rank == 0:
            print("Viewer is disabled in distributed training.")

    if cfg_param.joint and not cfg_param.optimise:
        evaluate_joint_ssim(local_rank, world_rank, world_size, cfg_param)
        return

    runner = Runner(local_rank, world_rank, world_size, cfg_param)

    if cfg_param.ckpt is not None:
        ckpts = [
            torch.load(file, map_location=runner.device, weights_only=True) for file in cfg_param.ckpt
        ]
        for k in runner.splats.keys():
            runner.splats[k].data = torch.cat([ckpt["splats"][k] for ckpt in ckpts])

        runner.retinex_net.load_state_dict(
            {k: torch.cat([ckpt["retinex_net"][k] for ckpt in ckpts]) for k in runner.retinex_net.state_dict().keys()}
        )

        runner.appearance_embeds.load_state_dict(
            {k: torch.cat([ckpt["appearance_embeds"][k] for ckpt in ckpts]) for k in
             runner.appearance_embeds.state_dict().keys()}
        )

        step = ckpts[0]["step"]
        runner.eval(step=step)
        runner.render_traj(step=step)
    else:
        runner.train()

def evaluate_joint_ssim(local_rank: int, world_rank: int, world_size: int, cfg: Config, trial: optuna.Trial | None = None) -> float:
    print(f"Starting Joint Training")
    print(f"Dataset 1: {cfg.data_dir}")
    print(f"Dataset 2: {cfg.data_dir_2}")

    cfg1 = copy.deepcopy(cfg)
    cfg1.data_dir = Path(cfg.data_dir)
    runner1 = Runner(local_rank, world_rank, world_size, cfg1)
    runner1.train(trial=trial)

    renders1 = {}
    dataloader1 = torch.utils.data.DataLoader(runner1.trainset, batch_size=1, shuffle=False)
    with torch.no_grad():
        for data in dataloader1:
            c2w = data["camtoworld"].to(runner1.device)
            Ks = data["K"].to(runner1.device)
            h, w = data["image"].shape[1:3]

            out = runner1.rasterize_splats(
                camtoworlds=c2w,
                Ks=Ks,
                width=w,
                height=h,
                sh_degree=cfg1.sh_degree,
                near_plane=cfg1.near_plane,
                far_plane=cfg1.far_plane,
            )
            colors = torch.clamp(out[0], 0.0, 1.0).squeeze(0).cpu()
            renders1[data["image_name"][0]] = colors

    del runner1
    torch.cuda.empty_cache()

    cfg2 = copy.deepcopy(cfg)
    cfg2.data_dir = Path(cfg.data_dir_2)
    runner2 = Runner(local_rank, world_rank, world_size, cfg2)
    runner2.train(trial=trial)

    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0)
    ssims = []

    joint_render_dir = cfg.result_dir / "joint_renders"
    joint_render_dir.mkdir(exist_ok=True, parents=True)

    dataloader2 = torch.utils.data.DataLoader(runner2.trainset, batch_size=1, shuffle=False)
    with torch.no_grad():
        for data in dataloader2:
            img_name = data["image_name"][0]
            if img_name not in renders1:
                continue

            c2w = data["camtoworld"].to(runner2.device)
            Ks = data["K"].to(runner2.device)
            h, w = data["image"].shape[1:3]

            out = runner2.rasterize_splats(
                camtoworlds=c2w,
                Ks=Ks,
                width=w,
                height=h,
                sh_degree=cfg2.sh_degree,
                near_plane=cfg2.near_plane,
                far_plane=cfg2.far_plane,
            )

            colors2 = torch.clamp(out[0], 0.0, 1.0).squeeze(0).cpu()
            colors1 = renders1[img_name]

            img1_ssim = colors1.permute(2, 0, 1).unsqueeze(0)
            img2_ssim = colors2.permute(2, 0, 1).unsqueeze(0)

            score = ssim_metric(img1_ssim, img2_ssim)
            ssims.append(score.item())

            side_by_side = torch.cat([colors1, colors2], dim=1)

            side_by_side_np = (side_by_side.numpy() * 255).astype(np.uint8)

            clean_img_name = img_name.replace("/", "_").replace("\\", "_")
            if not clean_img_name.endswith(".png"):
                clean_img_name = os.path.splitext(clean_img_name)[0] + ".png"

            save_path = joint_render_dir / f"joint_compare_{clean_img_name}"
            imageio.imwrite(str(save_path), side_by_side_np)

    del runner2
    torch.cuda.empty_cache()

    mean_ssim = sum(ssims) / len(ssims) if ssims else 0.0
    if world_rank == 0:
        print(f"Joint SSIM between {cfg.data_dir} and {cfg.data_dir_2}: {mean_ssim:.4f}")
        print(f"Saved comparisons to: {joint_render_dir}")

    return mean_ssim


def objective(trial: optuna.Trial, cfg: Config) -> float:
    cfg.save_ply = False
    cfg.save_images = False
    cfg.tb_save_image = False
    cfg.disable_video = True
    cfg.tb_every = 100000

    cfg.max_steps = 10000
    cfg.eval_steps = [2000, 5000, 8000, 10_000]

    strategy_type = trial.suggest_categorical("strategy_type", ["default", "mcmc"])

    if strategy_type == "default":
        absgrad = trial.suggest_categorical("default_absgrad", [True, False])

        cfg.strategy = DefaultStrategy(
            verbose=False,
            absgrad=absgrad,
            refine_stop_iter=7000
        )
    else:
        cfg.strategy = MCMCStrategy(verbose=False)

    cfg.means_lr = trial.suggest_float("means_lr", 1e-5, 1e-3, log=True)
    cfg.scales_lr = trial.suggest_float("scales_lr", 1e-4, 5e-2, log=True)
    cfg.opacities_lr = trial.suggest_float("opacities_lr", 1e-3, 1e-1, log=True)
    cfg.quats_lr = trial.suggest_float("quats_lr", 1e-4, 1e-2, log=True)
    cfg.sh0_lr = trial.suggest_float("sh0_lr", 1e-4, 1e-2, log=True)
    cfg.shN_lr = trial.suggest_float("shN_lr", 1e-5, 1e-3, log=True)

    cfg.retinex_opt_lr = trial.suggest_float("retinex_opt_lr", 1e-5, 1e-3, log=True)
    cfg.retinex_embedding_lr = trial.suggest_float("retinex_embedding_lr", 1e-6, 1e-3, log=True)
    cfg.appearance_embedding_lr = trial.suggest_float("appearance_embedding_lr", 1e-5, 5e-2, log=True)
    cfg.camera_net_lr = trial.suggest_float("camera_net_lr", 1e-5, 5e-3, log=True)
    cfg.illumination_field_lr = trial.suggest_float("illumination_field_lr", 1e-6, 1e-3, log=True)
    cfg.loss_opt_lr = trial.suggest_float("loss_opt_lr", 1e-6, 1e-3, log=True)

    cfg.retinex_embedding_dim = trial.suggest_categorical("retinex_embedding_dim", [16, 32, 64, 128])
    cfg.allow_chromatic_illumination = trial.suggest_categorical("allow_chromatic_illumination", [True, False])

    cfg.ssim_lambda = trial.suggest_float("ssim_lambda", 0.05, 0.8)
    cfg.lambda_low = trial.suggest_float("lambda_low", 0.1, 0.9)
    cfg.lambda_illumination = trial.suggest_float("lambda_illumination", 0.01, 5.0, log=True)
    cfg.lambda_2d = trial.suggest_float("lambda_2d", 0.1, 1.0)
    cfg.lambda_3d = trial.suggest_float("lambda_3d", 0.1, 1.0)

    if trial.suggest_categorical("use_opacity_reg", [True, False]):
        cfg.opacity_reg = trial.suggest_float("opacity_reg", 1e-4, 1e-1, log=True)
    else:
        cfg.opacity_reg = 0.0

    if trial.suggest_categorical("use_scale_reg", [True, False]):
        cfg.scale_reg = trial.suggest_float("scale_reg", 1e-4, 1e-1, log=True)
    else:
        cfg.scale_reg = 0.0

    if trial.suggest_categorical("use_exclusion", [True, False]):
        cfg.lambda_exclusion = trial.suggest_float("lambda_exclusion", 0.01, 1.0, log=True)
    else:
        cfg.lambda_exclusion = 0.0

    if trial.suggest_categorical("use_shn_reg", [True, False]):
        cfg.lambda_shn_reg = trial.suggest_float("lambda_shn_reg", 0.1, 2.0, log=True)
    else:
        cfg.lambda_shn_reg = 0.0

    if trial.suggest_categorical("use_illum_smoothness", [True, False]):
        cfg.lambda_illum_smoothness = trial.suggest_float("lambda_illum_smoothness", 0.01, 2.0, log=True)
    else:
        cfg.lambda_illum_smoothness = 0.0

    if trial.suggest_categorical("use_tv_loss", [True, False]):
        cfg.lambda_tv_loss = trial.suggest_float("lambda_tv_loss", 0.01, 2.0, log=True)
    else:
        cfg.lambda_tv_loss = 0.0

    weighting_strategy = trial.suggest_categorical("weighting_strategy", ["uncertainty", "learnt", "manual"])
    cfg.uncertainty_weighting = (weighting_strategy == "uncertainty")
    cfg.learnt_weighting = (weighting_strategy == "learnt")

    cfg.loss_adaptive_curve = trial.suggest_categorical("loss_adaptive_curve", [True, False])
    if cfg.loss_adaptive_curve:
        cfg.learn_adaptive_curve_lambdas = trial.suggest_categorical("learn_adaptive_curve_lambdas", [True, False])
        if weighting_strategy == "manual":
            cfg.lambda_illum_curve = trial.suggest_float("lambda_illum_curve", 0.1, 10.0, log=True)

    cfg.loss_smooth_edge_aware = trial.suggest_categorical("loss_smooth_edge_aware", [True, False])
    if cfg.loss_smooth_edge_aware and weighting_strategy == "manual":
        cfg.lambda_edge_aware_smooth = trial.suggest_float("lambda_edge_aware_smooth", 1.0, 15.0, log=True)

    cfg.loss_white_preservation = trial.suggest_categorical("loss_white_preservation", [True, False])
    if cfg.loss_white_preservation:
        cfg.luminance_threshold = trial.suggest_float("luminance_threshold", 50.0, 120.0)
        cfg.chroma_tolerance = trial.suggest_float("chroma_tolerance", 0.5, 5.0)
        cfg.gain = trial.suggest_float("gain", 1.0, 20.0, log=True)
        if weighting_strategy == "manual":
            cfg.lambda_white_preservation = trial.suggest_float("lambda_white_preservation", 0.5, 15.0, log=True)

    cfg.loss_exposure = trial.suggest_categorical("loss_exposure", [True, False])
    if cfg.loss_exposure:
        cfg.exposure_loss_patch_size = trial.suggest_categorical("exposure_loss_patch_size", [16, 32, 64, 128])
        cfg.exposure_mean_val = trial.suggest_float("exposure_mean_val", 0.3, 0.7)
        if weighting_strategy == "manual":
            cfg.lambda_illum_exposure = trial.suggest_float("lambda_illum_exposure", 0.05, 5.0, log=True)

    cfg.loss_perceptual_color = trial.suggest_categorical("loss_perceptual_color", [True, False])
    if cfg.loss_perceptual_color and weighting_strategy == "manual":
        cfg.lambda_perceptual_color = trial.suggest_float("lambda_perceptual_color", 1.0, 20.0, log=True)

    cfg.loss_variance = trial.suggest_categorical("loss_variance", [True, False])
    if cfg.loss_variance and weighting_strategy == "manual":
        cfg.lambda_illum_variance = trial.suggest_float("lambda_illum_variance", 0.1, 10.0, log=True)

    cfg.loss_histogram = trial.suggest_categorical("loss_histogram", [True, False])
    if cfg.loss_histogram and weighting_strategy == "manual":
        cfg.lambda_histogram = trial.suggest_float("lambda_histogram", 0.1, 5.0, log=True)

    cfg.loss_reflectance_spa = trial.suggest_categorical("loss_reflectance_spa", [True, False])
    if cfg.loss_reflectance_spa and weighting_strategy == "manual":
        cfg.lambda_reflect = trial.suggest_float("lambda_reflect", 0.05, 2.0, log=True)

    cfg.loss_chroma = trial.suggest_categorical("loss_chroma", [True, False])
    if cfg.loss_chroma and weighting_strategy == "manual":
        cfg.lambda_chroma = trial.suggest_float("lambda_chroma", 0.001, 1.0, log=True)

    try:
        if cfg.joint:
            return evaluate_joint_ssim(0, 0, 1, cfg, trial=trial)

        runner = Runner(0, 0, 1, cfg)

        runner.train(trial=trial)

        with open(f"{runner.stats_dir}/val_step{cfg.max_steps-1:04d}.json") as f:
            stats = json.load(f)

        return stats.get("ssim", 0)

    except optuna.exceptions.TrialPruned:
        raise
    except Exception as e:
        print(f"Trial failed with error: {e}")
        return 0.0

if __name__ == "__main__":
    configs = {
        "default": (
            "Gaussian splatting training using densification heuristics from the original paper.",
            Config(strategy=DefaultStrategy(verbose=True, refine_stop_iter=8000, absgrad=True)),
        ),
        "mcmc": (
            "Gaussian splatting training using MCMC.",
            Config(
                init_opa=0.5,
                init_scale=0.1,
                opacity_reg=0.01,
                scale_reg=0.01,
                strategy=MCMCStrategy(verbose=True),
            ),
        ),
    }
    config = tyro.extras.overridable_config_cli(configs)


    config.adjust_steps(config.steps_scaler)
    torch.set_float32_matmul_precision("high")

    if config.optimise:
        storage = optuna.storages.JournalStorage(
            optuna.storages.journal.JournalFileBackend(file_path="./retinex_optuna_study.log")
        )

        study = optuna.create_study(
            direction="maximize",
            study_name="retinex_optuna_study",
            storage=storage,
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(multivariate=True, group=True),
            pruner=optuna.pruners.SuccessiveHalvingPruner(min_resource=1000, reduction_factor=3)
        )

        study.optimize(lambda trial: objective(trial, config),
                       n_trials=config.num_trials,
                       gc_after_trial=True,
                       catch=(RuntimeError, ValueError, Exception),
                       show_progress_bar=True)

        print("Number of finished trials: ", len(study.trials))
        print("Best trials (Pareto front):")
        for t in study.best_trials:
            print(f"  Value: {t.values}")
            print("  Params: ")
            for key, value in t.params.items():
                print(f"    {key}: {value}")

    else:
        cli(main, config, verbose=True)