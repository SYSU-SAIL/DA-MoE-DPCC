# Hybrid Parallel Octree Modeling for Efficient Dynamic Point Cloud Compression

[English](README.md)

DA-MoE-DPCC 提供 C++ 八叉树编解码、PyTorch 占用预测模型，以及 KITTI Odometry 的数据预处理和率失真评测。

![DA-MoE-DPCC 压缩框架图](assets/framework.png)

多树混合并行复用已编码帧作为时序上下文，将不同帧、不同深度的八叉树节点组织到深度–帧对角线窗口中并行编解码。深度自适应 MoE-Transformer 在同一个模型中适应不同八叉树深度的特征分布，以提升占用预测准确性。

## 安装与数据准备

在仓库根目录执行英文 README 的[安装和构建步骤](README.md#1-install-and-build)。启用虚拟环境，并把本地 C++ 扩展所在目录加入 `PYTHONPATH`。建议使用带 CUDA 的 PyTorch。原始实验使用 NVIDIA GeForce RTX 3090。首次加载编解码器时会编译算术编码扩展。

从 KITTI Odometry 下载 Velodyne 激光点云。解压后将 `dataset/sequences` 目录传给预处理脚本，其中扫描路径形如 `11/velodyne/000000.bin`。 [KITTI 官方下载页](https://www.cvlibs.net/datasets/kitti/eval_odometry.php)

```bash
# 默认处理 11–21 序列各自的前 300 帧，并生成 R1–R6
python -m scripts.prepare_kitti --input /path/to/KITTI/dataset/sequences --output data/kitti

# 先用 11 序列前 10 帧跑通 R3
python -m scripts.prepare_kitti --input /path/to/KITTI/dataset/sequences \
  --output data/kitti-smoke --sequences 11 --rates R3 --frames 10
```

脚本按文件名顺序读取扫描，保留 XYZ，将 float32 坐标除以 0.001 并取整到毫米，加 131072 偏置，再限制到无符号 18 位范围。各码率点以其量化步长取最近格点，使用 ties-to-even，合并量化后重合的点。参考点云保留原点数。R1–R6 的步长依次为 512、256、64、32、8、4 mm。

若要与已有评测逐字节对照，直接复用当时的参考 PLY、各码率点量化 PLY 和帧子集。目录结构为 `<data-root>/reference/<序列>/` 和 `<data-root>/<码率点>/<序列>/`，相对帧文件名必须匹配。两种输入方式均按序列独立编码，并要求至少两帧。

## 确定性评测

使用原 PCC4DEC 稀疏模型 checkpoint，例如原工程的 `checkpoint/10-30-10/dec.pth.tar`。评测读取 checkpoint 中的 `model` 字段，兼容 DDP 的 `module.` 前缀。网络结构和各码率点窗口参数已收录在 [configs](configs/) 中。

将下载的预训练稀疏模型权重保存为 `checkpoints/dec.pth.tar`，即可使用下方评测命令。 [在 Google Drive 下载模型权重](https://drive.google.com/drive/folders/11mJFbvqSJkai0qLP4F64T4KYkszLyqlK?usp=drive_link)

**启动 Python 前**设置下列环境变量。评测固定 Python、NumPy 和 PyTorch 的随机种子，启用 PyTorch 确定性算子并关闭 cuDNN benchmark。模型以 FP32 推理，`eval()` 关闭 dropout 和路由抖动。逐字节对照时还需固定权重、输入顺序、参数、batch size、GPU 和软件版本。 [PyTorch 复现说明](https://docs.pytorch.org/docs/stable/notes/randomness.html)

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONHASHSEED=0

python eval.py --data-root data/kitti-smoke --checkpoint checkpoints/dec.pth.tar \
  --sequences 11 --rates R3 --output results/kitti-smoke --decode

python eval.py --data-root data/kitti --checkpoint checkpoints/dec.pth.tar \
  --output results/kitti-all
```

每次运行使用新的输出目录。 `summary.csv` 按序列和码率点汇总，`frames.csv` 记录逐帧点数、压缩字节数和 BPP。默认 `bpp` 为后续预测帧的 `.bg` 与 `.en` 总比特数除以原始总点数，`mean_frame_bpp` 为逐帧 BPP 的算术平均。首帧作为时序参考，只生成 `.bg`，含首帧开销的指标见 `bpp_with_reference`。

`--decode` 额外输出量化坐标下的重建 PLY。量化坐标 `q` 转回米的公式为 `(q * 量化步长 - 131072) / 1000`。如需 D1/D2 PSNR 与 Chamfer 距离，按英文 README 的[失真评测步骤](README.md#optional-d1-d2-and-chamfer-distance)构建 `pc_error` 并传入 `--pc-error`。PSNR 峰值为 30000，CSV 汇总按预测帧取算术平均。

## 许可证

DA-MoE-DPCC 采用 [GNU 通用公共许可证第 3 版（GPL-3.0）](LICENSE)。第三方代码保留各自的授权声明。 [第三方许可证说明](README.md#licenses)
