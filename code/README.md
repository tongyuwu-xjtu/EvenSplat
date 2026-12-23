# EvenSplat

**Coupled 2D–3D Decomposition for Gaussian Splatting under Exposure and Illumination Variation**

[Project page](https://tongyuwu-xjtu.github.io/EvenSplat/) · [Paper](https://arxiv.org/abs/2610.01876)

EvenSplat couples per-image decomposition with a shared 3D scene representation to reconstruct scenes under varying exposure and illumination.

## Installation

Use a dedicated Linux environment with an NVIDIA GPU, a compatible C++ compiler and the CUDA toolkit including nvcc. The example below targets Python 3.10 and CUDA 12.4. The bundled gsplat contains custom rasterization code. Use a fresh environment to avoid importing another installation.

```bash
git clone --filter=blob:none --sparse https://github.com/tongyuwu-xjtu/EvenSplat.git
cd EvenSplat
git sparse-checkout set code
cd code
conda create -n evensplat python=3.10 -y
conda activate evensplat
python -m pip install "setuptools<81" wheel ninja
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation 'git+https://github.com/NVlabs/tiny-cuda-nn.git#subdirectory=bindings/torch'
python -m pip install --no-build-isolation -e .
```

## Train and evaluate

Prepare a COLMAP scene with paired filename lists in matching order, one filename per line. MIXED.txt lists the varying-light inputs and GT.txt lists their corresponding reference images. Both sets should be registered in the reconstruction.

```text
LogHC/
  images/
  images_4/       # optional precomputed 4x downsampled images
  sparse/0/       # cameras, images and points3D
  MIXED.txt
  GT.txt
```

From the code directory, supply the scene path and a new output path. The first run may download pretrained weights for LPIPS.

```bash
CUDA_VISIBLE_DEVICES=0 bash examples/run_tests_normal.sh /path/to/LogHC results/LogHC
```

The launcher uses factor 4, holds out every eighth pair, stops refinement at step 7,000 and evaluates and saves at step 10,000. It passes `--strategy.no-absgrad` for the intrinsic rendering path. See `examples/config.py` and `examples/simple_trainer_ours.py` for the current research settings. The example is a starting point. Individual experiments in the paper may use different schedules or weights. Training data and checkpoints are excluded.

## Citation

```bibtex
@inproceedings{wu2027evensplat,
  title     = {{EvenSplat}: Coupled {2D}--{3D} Decomposition for Gaussian Splatting under Exposure and Illumination Variation},
  author    = {Wu, Tongyu and Edwards, Jacob and Cui, Ziteng and Jiang, Caigui and Wang, Cheng},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
```

## Acknowledgments

This implementation adapts [gsplat](https://github.com/nerfstudio-project/gsplat) for EvenSplat, including changes to the trainer, data loading, distributed execution and CUDA rasterization. See [LICENSE](LICENSE) and [gsplat citations](CITATION.bib). The bundled [GLM headers](gsplat/cuda/csrc/third_party/glm/) retain their [license](gsplat/cuda/csrc/third_party/glm/copying.txt).
