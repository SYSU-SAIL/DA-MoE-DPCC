# Hybrid Parallel Octree Modeling for Efficient Dynamic Point Cloud Compression

[中文说明](README.cn.md)

DA-MoE-DPCC includes the C++ octree codec, the PyTorch occupancy model, and KITTI Odometry preprocessing and rate–distortion evaluation.

![DA-MoE-DPCC compression framework](assets/framework.png)

Multi-tree hybrid parallelism reuses encoded frames as temporal context and groups nodes from different frames and depths into depth–frame diagonal windows for parallel encoding and decoding. A depth-aware MoE-Transformer adapts occupancy prediction to different feature distributions across octree depths within a single model.

## 1. Install and build

Run the commands below from the repository root. Use Python 3.10, CMake 3.18 or later, Eigen 3.4, and a C++ compiler with C++17 support. NVIDIA CUDA is recommended for KITTI evaluation. The codec uses the CPU when CUDA is unavailable. The original experiments used NVIDIA GeForce RTX 3090 GPUs.

On Ubuntu 22.04:

```bash
sudo apt-get install build-essential cmake libeigen3-dev python3.10-dev python3.10-venv
python3.10 -m venv .venv
source .venv/bin/activate

# Install the PyTorch wheel that matches your driver. This example uses CUDA 13.2.
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu132
python -m pip install -r requirements.txt

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v python)" \
  -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build --parallel

export PYTHONPATH="$PWD/build${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_EXTENSIONS_DIR="$PWD/build/torch_extensions"
python -c "import DEC_PCCX_PY; import torch; print('CUDA available:', torch.cuda.is_available())"
```

For a Linux CPU-only installation, use the [PyTorch CPU wheel](https://pytorch.org/get-started/previous-versions/) in the first pip command. If Eigen is installed outside the standard search paths, pass `-DEIGEN3_INCLUDE_DIR=/path/to/eigen-3.4.0` to CMake. The directory must contain `Eigen/` and `unsupported/Eigen/`. PyTorch compiles the bundled arithmetic coder on the first codec import using Ninja.

## 2. Prepare KITTI Odometry

Download the Velodyne laser dataset and extract it so that the input contains `sequences/11/velodyne/000000.bin`, and likewise for sequences `12`–`21`. Use the KITTI Odometry download. [KITTI Vision Benchmark Suite](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)

```bash
python -m scripts.prepare_kitti \
  --input /path/to/KITTI/dataset/sequences \
  --output data/kitti
```

This writes matching frame names under `data/kitti/reference/<sequence>/` and `data/kitti/R1/<sequence>/` through `data/kitti/R6/<sequence>/`. The default uses the first 300 frames of each sequence from 11 through 21, matching the original evaluation subset. Use `--sequences 11 --rates R3 --frames 10` for a short run. Each sequence needs at least two frames.

The script keeps XYZ, divides the float32 coordinates by 0.001, rounds to integer millimeters, adds an offset of 131072, and clips to the unsigned 18-bit range. It rounds each biased coordinate to the nearest grid index, clips upper-edge indices to the octree bound, and merges duplicates for each rate. Rounding uses NumPy ties-to-even. Reference PLYs preserve the source point count. The output reports how many coordinates were clipped per sequence.

| Rate | Step (mm) | Octree depth | Extent | Spatial window | Reference window | Anchor nodes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| R1 | 512 | 9 | 512 | 512 | 1024 | 128 |
| R2 | 256 | 10 | 1024 | 1024 | 2048 | 256 |
| R3 | 64 | 12 | 4096 | 2048 | 4096 | 512 |
| R4 | 32 | 13 | 8192 | 2048 | 4096 | 512 |
| R5 | 8 | 15 | 32768 | 2048 | 4096 | 512 |
| R6 | 4 | 16 | 65536 | 2048 | 4096 | 512 |

For a bitstream comparison against a previous run, reuse its exact PLY inputs and frame subset. Existing shifted millimeter and quantized PLYs can be mounted in the same layout using symlinks. Each rate requires the same relative PLY filenames as `reference/`. The encoder processes those names in lexicographic order and starts a separate bitstream for each sequence.

## 3. Run deterministic evaluation

Use the original sparse PCC4DEC checkpoint, for example `checkpoint/10-30-10/dec.pth.tar` from an existing setup. Checkpoint weights go under the `model` key. Checkpoints with DDP's `module.` prefix load directly. The repository provides the [matching network settings](configs/network_sparse.yaml) and [rate-point settings](configs/kitti.yaml).

Save the pretrained sparse checkpoint as `checkpoints/dec.pth.tar` to use the evaluation commands below. [Download model weights from Google Drive](https://drive.google.com/drive/folders/11mJFbvqSJkai0qLP4F64T4KYkszLyqlK?usp=drive_link)

Set the cuBLAS workspace configuration **before starting Python**. Keep this setting for encoding and decoding, including when using the Python APIs directly. The evaluation CLI fixes the Python, NumPy, and PyTorch random seeds, disables cuDNN benchmarking, and uses deterministic PyTorch operations. Inference runs in FP32 with dropout and router jitter disabled through `eval()`. Keep the input frame order, checkpoint, network settings, batch size, hardware, and PyTorch/CUDA versions fixed for exact comparisons. [PyTorch reproducibility documentation](https://docs.pytorch.org/docs/stable/notes/randomness.html)

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0

# One sequence and one rate, with reconstruction
python eval.py --data-root data/kitti --checkpoint checkpoints/dec.pth.tar \
  --sequences 11 --rates R3 --output results/kitti-r3 --decode

# All configured KITTI sequences and rate points
python eval.py --data-root data/kitti --checkpoint checkpoints/dec.pth.tar \
  --output results/kitti-all
```

Each run needs a new output directory. `summary.csv` reports one row per sequence and rate. `<rate>/<sequence>/frames.csv` reports each predicted frame and its original point count, byte counts, and BPP.

- `bpp` is total `.bg` plus `.en` bits divided by total original points across the predicted frames. `mean_frame_bpp` is the arithmetic mean of per-frame BPP.
- The first frame seeds temporal prediction and has only a `.bg` stream. `reference_bytes` and `bpp_with_reference` record its overhead.
- `--decode` writes reconstructed PLYs under `decoded/`, in quantized grid coordinates. Convert a coordinate `q` to meters with `(q * step - 131072) / 1000`.
- Keep both streams and the sequence order for decoding. The header and entropy stream names use zero-based positions in the sequence.

### Optional D1, D2, and Chamfer distance

Install the metric dependencies and build MPEG `pc_error` version 0.13.5, the version used in the original evaluation. [MPEG dmetric release](https://github.com/MPEGGroup/mpeg-pcc-dmetric/releases/tag/release-v0.13.5)

```bash
python -m pip install open3d==0.20.0 scipy==1.15.3
git clone --branch release-v0.13.5 --depth 1 https://github.com/MPEGGroup/mpeg-pcc-dmetric.git build/mpeg-pcc-dmetric
cmake -S build/mpeg-pcc-dmetric/source -B build/dmetric -DCMAKE_BUILD_TYPE=Release
cmake --build build/dmetric --parallel
find build/dmetric -type f -name pc_error

python eval.py --data-root data/kitti --checkpoint checkpoints/dec.pth.tar \
  --sequences 11 --rates R3 --output results/kitti-r3-rd --decode \
  --pc-error /path/to/built/pc_error
```

The CSVs include symmetric D1/D2 PSNR with peak 30000 and symmetric squared Chamfer distance in mm². The evaluator estimates reference normals using Open3D and uses one `pc_error` thread. The summary takes the arithmetic mean of the predicted frames' scores. With `--decode`, it measures the decoded frames. Otherwise it measures the corresponding quantized inputs.

## Source layout

| Path | Purpose |
| --- | --- |
| `native/` | C++ octree context, reconstruction, and `DEC_PCCX_PY` binding |
| `model/` | Occupancy model and learned expert routing |
| `dataset/` | Frame ordering and context tensors for encoding and decoding |
| `utils/` | Python codec APIs, arithmetic coding, and distortion helpers |
| `scripts/prepare_kitti.py` | KITTI Velodyne data preparation |
| `configs/`, `eval.py` | Checkpoint architecture, rate points, and evaluation CLI |

## Licenses

DA-MoE-DPCC is released under the [GNU General Public License, version 3 (GPL-3.0)](LICENSE). Switch Transformers portions retain the [Apache 2.0 license](LICENSES/SwitchTransformers-Apache-2.0.txt). The arithmetic coder includes code derived from [torchac](https://github.com/fab-jul/torchac) and carries its [GPL-3.0 license](LICENSES/torchac-GPL-3.0.txt). The native tree also retains the AVS, LZ4, and nanoflann notices in their source files.
