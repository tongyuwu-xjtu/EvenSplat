from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from gsplat import MCMCStrategy, DefaultStrategy


@dataclass
class Config:
    disable_viewer: bool = True
    ckpt: list[str] | None = None
    compression: Literal["png"] | None = None
    render_traj_path: str = "interp"

    data_dir: Path = Path("/workspace/ceiling")
    data_factor: int = 1
    result_dir: Path = Path("/workspace/result")
    test_every: int = 8
    patch_size: int | None = None
    global_scale: float = 1.0
    normalize_world_space: bool = True
    camera_model: Literal["pinhole", "ortho", "fisheye"] = "pinhole"

    port: int = 4000

    batch_size: int = 1
    steps_scaler: float = 1.0

    max_steps: int = 10_000
    eval_steps: list[int] = field(default_factory=lambda: [10_000])
    save_steps: list[int] = field(default_factory=lambda: [10_000])
    save_ply: bool = True
    ply_steps: list[int] = field(default_factory=lambda: [10_000])
    disable_video: bool = False

    init_type: str = "sfm"
    init_num_pts: int = 100_000
    init_extent: float = 3.0
    sh_degree: int = 3
    sh_degree_interval: int = 1000
    init_opa: float = 0.1
    init_scale: float = 1.0
    opacity_reg: float = 0.0
    scale_reg: float = 0.0
    ssim_lambda: float = 0.45

    near_plane: float = 0.01
    far_plane: float = 1e10

    strategy: DefaultStrategy | MCMCStrategy = field(
        default_factory=lambda: MCMCStrategy(verbose=True)
    )

    means_lr: float = 1.6e-4
    scales_lr: float = 0.014
    opacities_lr: float = 1.2e-2
    quats_lr: float = 1e-3
    sh0_lr: float = 2.5e-3
    shN_lr: float = 2.5e-3 / 20

    tb_every: int = 1000
    tb_save_image: bool = False

    lpips_net: Literal["vgg", "alex"] = "alex"

    lambda_low: float = 0.80
    lambda_illumination: float = 0.45
    lambda_edge_aware_smooth: float = 1.0#3.0
    lambda_illum_curve: float = 0.5#1.0
    exposure_weight_start: float = 1.5
    exposure_weight_end: float = 1.0
    exposure_decay_start_step: int = 0
    exposure_decay_end_step: int = 10000
    lambda_illum_exposure: float = 1.5
    lambda_white_preservation: float = 0.2#3.6
    lambda_perceptual_color: float = 0.1
    lambda_chroma: float = 0.1
    lambda_illum_variance: float = 1.0
    lambda_reflect: float = 2.0
    lambda_histogram: float = 1

    luminance_threshold: float = 95.0
    chroma_tolerance: float = 2.4
    gain: float = 9.8

    exposure_loss_patch_size: int = 128
    exposure_mean_val: float = 0.48

    depth_loss: bool = True
    """Enable sparse COLMAP depth loss."""
    depth_lambda: float = 0.1
    """Weight for sparse COLMAP depth loss."""
    depth_loss_minstep: int = 2500
    depth_loss_maxstep: int = 10000


    learn_adaptive_curve_lambdas: bool = False
    learn_adaptive_curve_use_embedding: bool = False

    allow_chromatic_illumination: bool = False

    loss_adaptive_curve: bool = True
    loss_smooth_edge_aware: bool = True
    loss_white_preservation: bool = True

    loss_exposure: bool = True
    loss_perceptual_color: bool = False
    loss_variance: bool = False
    loss_histogram: bool = False
    loss_reflectance_spa: bool = True
    loss_chroma: bool = True

    uncertainty_weighting: bool = False
    learnt_weighting: bool = False

    lambda_exclusion: float = 0.0
    lambda_shn_reg: float = 0.8
    lambda_consistency: float = 0.0

    lambda_2d: float = 0.5
    lambda_3d: float = 0.5

    lambda_illum_smoothness: float = 0.0
    lambda_tv_loss: float = 0.0
    lambda_reflectance_reg: float = 0.0
    lambda_gray_world: float = 0.0
    lambda_camera_reg: float = 0.0
    lambda_illum_reg: float = 0.0

    save_images: bool = True

    postfix: str = ""

    retinex_opt_lr: float = 2e-3
    retinex_embedding_lr: float = 5e-3
    loss_opt_lr: float = 1e-4

    appearance_embedding_lr: float = 6e-3
    camera_net_lr: float = 3e-4
    illumination_field_lr: float = 6e-5

    use_crn: bool = True
    use_local_exposure: bool = True
    local_exposure_start_step: int = 6000
    local_exposure_ramp_steps: int = 10
    local_exposure_grid_size: int = 32
    local_exposure_downscale: int = 8
    local_exposure_out_ch: int = 1
    local_exposure_max_log_gain: float = 1.5
    local_exposure_lr: float = 3e-3
    relative_guidance_tau: float = 0.45
    relative_guidance_sharpness: float = 8.0
    relative_guidance_floor: float = 0.15


    lambda_local_comp_small: float = 0.001
    lambda_local_comp_tv: float = 0.0
    lambda_local_comp_outside: float = 0.01
    lambda_local_comp_guidance: float = 0.0005
    lambda_local_comp_negative: float = 0.00
    retinex2d_loss_stop_start_step: int = 10000
    retinex2d_loss_stop_ramp_steps: int = 100

    use_relative_illumination: bool = False
    relative_illumination_eps: float = 1e-6
    relative_illumination_min: float = 0.05

    retinex_embedding_dim: int = 128

    freeze_step: int = 10_000

    optimise: bool = False
    joint: bool = False
    data_dir_2: str = ""
    num_trials: int = 200

    def adjust_steps(self, factor: float) -> None:
        self.eval_steps = [int(i * factor) for i in self.eval_steps]
        self.save_steps = [int(i * factor) for i in self.save_steps]
        self.ply_steps = [int(i * factor) for i in self.ply_steps]
        self.max_steps = int(self.max_steps * factor)
        self.sh_degree_interval = int(self.sh_degree_interval * factor)

        self.local_exposure_start_step = int(self.local_exposure_start_step * factor)
        self.local_exposure_ramp_steps = int(self.local_exposure_ramp_steps * factor)

        if self.retinex2d_loss_stop_start_step >= 0:
            self.retinex2d_loss_stop_start_step = int(
                self.retinex2d_loss_stop_start_step * factor
            )

        if self.retinex2d_loss_stop_ramp_steps >= 0:
            self.retinex2d_loss_stop_ramp_steps = int(
                self.retinex2d_loss_stop_ramp_steps * factor
            )

        self.freeze_step = int(self.freeze_step * factor)
        self.depth_loss_minstep = int(self.depth_loss_minstep * factor)
        self.depth_loss_maxstep = int(self.depth_loss_maxstep * factor)

        strategy = self.strategy

        if isinstance(strategy, DefaultStrategy):
            strategy.refine_start_iter = int(strategy.refine_start_iter * factor)
            strategy.refine_stop_iter = int(strategy.refine_stop_iter * factor)
            strategy.reset_every = int(strategy.reset_every * factor)
            strategy.refine_every = int(strategy.refine_every * factor)
        elif isinstance(strategy, MCMCStrategy):
            strategy.refine_start_iter = int(strategy.refine_start_iter * factor)
            strategy.refine_stop_iter = int(strategy.refine_stop_iter * factor)
            strategy.refine_every = int(strategy.refine_every * factor)