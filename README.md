<p align="center">
  <img src="assets/teaser.png" width="100%">
</p>

<h1 align="center">LingBot-Map MLX</h1>
<h3 align="center">Streaming 3D Reconstruction on Apple Silicon</h3>

<p align="center">
  <a href="https://github.com/robbyant/lingbot-map"><img src="https://img.shields.io/badge/Original-LingBot--Map-blue" alt="Original Repo"></a>
  <a href="https://arxiv.org/abs/2604.14141"><img src="https://img.shields.io/static/v1?label=Paper&message=arXiv&color=red&logo=arxiv" alt="Paper"></a>
  <a href="https://github.com/ml-explore/mlx"><img src="https://img.shields.io/badge/Framework-Apple%20MLX-black?logo=apple" alt="MLX"></a>
  <a href="LICENSE.txt"><img src="https://img.shields.io/badge/License-Apache--2.0-green" alt="License"></a>
</p>

<p align="center">
  <b>An unofficial port of <a href="https://github.com/robbyant/lingbot-map">LingBot-Map</a> (Geometric Context Transformer) from PyTorch/CUDA to <a href="https://github.com/ml-explore/mlx">Apple MLX</a>, enabling streaming 3D reconstruction directly on Mac with Apple Silicon.</b>
</p>

---

## Demo Results

<table>
<tr>
<td align="center"><b>Original Video</b></td>
<td align="center"><b>3D Point Cloud Reconstruction</b></td>
</tr>
<tr>
<td align="center">

https://github.com/anmolduainter/lingbot-map-mlx/raw/main/assets/mlx_original_video.mp4

</td>
<td align="center">

https://github.com/anmolduainter/lingbot-map-mlx/raw/main/assets/mlx_3d_reconstruction.mp4

</td>
</tr>
</table>

> Captured on Apple Silicon Mac (16GB unified memory) using this MLX port with the [Viser](https://github.com/nerfstudio-project/viser) 3D viewer.

---

## Overview

[LingBot-Map](https://github.com/robbyant/lingbot-map) is a feed-forward 3D foundation model that performs streaming 3D reconstruction from monocular video, producing camera poses, depth maps, and dense 3D point clouds in real-time. The original implementation requires PyTorch + CUDA + FlashInfer, restricting it to NVIDIA GPUs.

This repository rewrites the **entire inference pipeline in [Apple MLX](https://github.com/ml-explore/mlx)**, making it run natively on any Apple Silicon Mac (M1/M2/M3/M4/M5) using unified memory — no NVIDIA GPU required.

### What's Ported

- Full Geometric Context Transformer (GCT) architecture in MLX
- DINOv2 ViT-L/14 backbone with proper NHWC tensor layout
- Streaming inference with dict-based KV cache (replaces FlashInfer paged attention)
- Windowed inference for long sequences with cross-window alignment
- Camera and DPT prediction heads
- 2D/3D RoPE (real-valued cos/sin, replaces PyTorch complex-number implementation)
- Weight converter from PyTorch checkpoint to MLX format

---

## How the Streaming Algorithm Works

LingBot-Map uses a **Geometric Context Transformer (GCT)** — a feed-forward transformer that processes video frames sequentially and predicts 3D structure in a single pass, without any iterative optimization (no bundle adjustment, no SLAM loop closures). Here's how the full pipeline works:

### Step 1: Feature Extraction

Each input frame is resized to 518px (longest side, divisible by the 14px patch size) and passed through a frozen **DINOv2 ViT-L/14** backbone. This produces 1024-dimensional patch tokens for every 14x14 pixel patch in the image — for a 518x294 image, that's 37x21 = 777 patch tokens per frame.

### Step 2: Scale Phase (Bidirectional Attention)

The first N frames (controlled by `--num_scale_frames`, default 4) are processed together with **bidirectional attention** — every frame can attend to every other frame. This establishes a stable metric scale and global reference for the entire reconstruction. These scale frames become permanent anchors in the KV cache and are never evicted.

Each frame gets special tokens appended to its patch tokens: 1 camera token (for pose prediction), 4 register tokens (for global information aggregation), and 1 scale token. The combined tokens pass through 12 frame blocks (within-frame self-attention) and then 12 global blocks (cross-frame attention).

### Step 3: Streaming Phase (Causal Attention)

After the scale phase, remaining frames are processed **one at a time causally** — each new frame can attend to all previously cached frames but not to future ones. This is what makes it "streaming": the model never needs to see the full video upfront.

The KV cache stores keys and values from all past frames. A **sliding window** (default 64 frames) controls how many past frames each new frame can attend to. Frames outside the sliding window are evicted from the patch cache (but scale frames are always retained). This bounds memory usage while maintaining temporal context.

**Camera head refinement** (`--camera_iterations`, default 2) iteratively refines the predicted camera pose for each frame. Each iteration feeds the current pose estimate back through a causal attention block for correction. More iterations = more accurate poses but slower. Setting it to 1 skips refinement and is ~30% faster.

### Step 4: Prediction Heads

After the transformer processes each frame, two prediction heads decode the aggregated features:

- **Camera Head**: Extracts the camera token → predicts a 9D pose encoding (3D translation + 4D quaternion rotation + field of view) → converted to standard 3x4 extrinsic and 3x3 intrinsic camera matrices.
- **DPT Head** (Dense Prediction Transformer): Fuses multi-scale features from 4 transformer layers → predicts per-pixel **depth** and **confidence** maps via transposed convolution upsampling.

### Step 5: 3D Unprojection

Each pixel's depth value is unprojected into 3D world coordinates using the predicted camera intrinsics (focal length, principal point) and extrinsics (rotation + translation). The result is a dense 3D point cloud with per-point RGB color from the original image.

### Confidence Thresholding

The model outputs a **confidence score** for every predicted depth value. Points with low confidence (occluded regions, textureless surfaces, sky, reflections) produce noisy 3D points. The `--conf_threshold` (default **1.5**) filters out points below this confidence — only points the model is reasonably certain about are displayed in the viewer.

In our church benchmark, **77.9% of points** exceeded this threshold, meaning ~22% of pixels were filtered out as unreliable. You can lower the threshold to see more points (noisier) or raise it for a cleaner point cloud.

---

## Windowed Mode: Processing Long Videos

### The Problem

Streaming mode keeps all past frames in the KV cache. The original model was trained with Video RoPE on 320 views — **performance degrades when the KV cache stores more than ~320 frames**, and memory grows linearly. On a 16GB Mac, you'll hit memory limits around 30-40 frames in streaming mode.

### The Solution: Overlapping Windows

Windowed mode splits the video into fixed-size windows (default `--window_size 20`) with **4-frame overlap** between consecutive windows. Each window runs a completely independent streaming pass:

```
Window 1: frames [0,  1,  2,  ..., 19]
Window 2: frames [16, 17, 18, 19, 20, 21, ..., 35]
Window 3: frames [32, 33, 34, 35, 36, 37, ..., 51]
                   ↑ overlap region ↑
```

Each window gets a fresh KV cache, so **memory stays constant at ~6 GB regardless of video length**. A 286-frame video produces 18 windows; a 1000-frame video produces 63 windows — same peak memory.

### Cross-Window Alignment

Because each window runs independently, its predicted 3D points and camera poses are in a **window-local coordinate system**. To stitch them into a single coherent reconstruction, we compute a **7-DoF similarity transform** (scale + rotation + translation) between consecutive windows using the overlapping frames:

1. Take the 3D point clouds from the 4 overlapping frames in both windows
2. Compute the similarity transform that best aligns them (least-squares fit)
3. Apply this transform to all points and camera poses in the new window

This propagates the global coordinate system from window 1 through all subsequent windows.

### Window Size Trade-offs

| Window Size | Memory | Per-Window Time | Alignment Quality | Recommendation |
|-------------|--------|-----------------|-------------------|----------------|
| **10** | ~4 GB | ~8s | Lower — fewer frames for context | Tight memory budgets only |
| **20** | ~6 GB | ~17s (early), ~53s (avg) | Good — sufficient context per window | **Default for 16GB Mac** |
| **30** | ~8 GB | ~25s+ | Better — more context, fewer alignment seams | 16GB with `--keyframe_interval 2` |
| **40+** | ~10+ GB | Varies | Best — fewer windows = fewer alignment points | **32GB+ recommended** |

**Larger windows = better alignment** because: (a) each window has more temporal context for the transformer to reason about, producing more accurate poses and depth; and (b) fewer total windows means fewer alignment seams where error can accumulate.

The 4-frame overlap is fixed and provides the alignment signal between windows. If alignment quality is a priority and you have the memory, increase `--window_size` rather than tuning other parameters.

### Keyframe Interval

Within each window, `--keyframe_interval N` controls which frames are stored in the KV cache. With `--keyframe_interval 2`, only every 2nd frame's KV pairs are cached — non-keyframes still produce predictions but don't consume cache memory. This effectively doubles the number of frames you can fit in a window for the same memory budget.

---

## Visualization

The 3D viewer runs at `http://localhost:8080` using [Viser](https://github.com/nerfstudio-project/viser), an interactive browser-based 3D viewer. Once inference completes:

- **Point Cloud**: The reconstructed 3D points are rendered with per-point RGB color from the original video frames. Points are spatially downsampled by `--downsample_factor` (default 10) to keep the viewer responsive — every 10th point along each spatial dimension is displayed.
- **Camera Frustums**: The estimated camera trajectory is shown as a sequence of frustums, one per frame, showing the position and orientation of the camera at each timestep.
- **Playback**: Animated playback steps through the frames, highlighting each camera's position in the trajectory.
- **Controls**: Orbit (left-click drag), zoom (scroll), and pan (right-click drag) to explore the reconstruction from any angle.

The viewer stays running until you kill the process — you can take your time exploring and screen-recording the result.

---

## Requirements

- Apple Silicon Mac (M1/M2/M3/M4/M5)
- 16GB+ unified memory (32GB+ recommended for long sequences)
- macOS 13+
- Python 3.10+

## Installation

```bash
# Create environment
conda create -n lingbot-mlx python=3.10 -y
conda activate lingbot-mlx

# Install the package
pip install -e .

# Install visualization dependencies (3D viewer)
pip install -e ".[vis]"
```

## Download & Convert Weights

The model weights are downloaded from the original authors' [HuggingFace repository](https://huggingface.co/robbyant/lingbot-map) and converted to MLX format. No retraining is involved — the weights are identical, just transposed to match MLX's NHWC tensor layout.

```bash
# Step 1: Download the PyTorch checkpoint (~4.6 GB)
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download('robbyant/lingbot-map', 'lingbot-map.pt', local_dir='checkpoints')
"

# Step 2: Convert to MLX format (float16, ~2.3 GB)
python -c "
import torch, numpy as np, gc

ckpt = torch.load('checkpoints/lingbot-map.pt', map_location='cpu', weights_only=False)
state_dict = ckpt.get('model', ckpt)
del ckpt; gc.collect()

# ConvTranspose2d layers need a different transpose than Conv2d
conv_transpose_keys = {
    'depth_head.resize_layers.0.weight',
    'depth_head.resize_layers.1.weight',
}
SKIP_TRANSPOSE = {
    'aggregator.camera_token',
    'aggregator.register_token',
    'aggregator.scale_token',
}

weights = {}
for key, tensor in state_dict.items():
    arr = tensor.float().numpy()
    if key in conv_transpose_keys:
        # PyTorch ConvTranspose2d: (I, O, kH, kW) -> MLX: (O, kH, kW, I)
        arr = np.transpose(arr, (1, 2, 3, 0))
    elif arr.ndim == 4 and key.endswith('.weight') and key not in SKIP_TRANSPOSE:
        # PyTorch Conv2d: (O, I, kH, kW) -> MLX: (O, kH, kW, I)
        arr = np.transpose(arr, (0, 2, 3, 1))
    weights[key] = arr.astype(np.float16)

np.savez('checkpoints/lingbot-map-mlx-f16-fixed.npz', **weights)
print(f'Saved {len(weights)} parameters to checkpoints/lingbot-map-mlx-f16-fixed.npz')
"

# Optional: remove the PyTorch checkpoint to save ~4.6 GB
rm checkpoints/lingbot-map.pt
```

## Quick Start

Download example images from the [original repository](https://github.com/robbyant/lingbot-map/tree/main/example), then:

```bash
python demo_mlx.py \
    --weights checkpoints/lingbot-map-mlx-f16-fixed.npz \
    --image_folder example/church \
    --max_frames 20 \
    --port 8080
```

Open http://localhost:8080 in your browser to view the interactive 3D reconstruction.

---

## Usage

### Streaming Mode (short sequences, up to ~30 frames on 16GB)

```bash
python demo_mlx.py \
    --weights checkpoints/lingbot-map-mlx-f16-fixed.npz \
    --image_folder example/church \
    --max_frames 30 \
    --mode streaming \
    --num_scale_frames 4 \
    --camera_iterations 1 \
    --dtype float16 \
    --port 8080
```

### Windowed Mode (long sequences, 100+ frames)

```bash
python demo_mlx.py \
    --weights checkpoints/lingbot-map-mlx-f16-fixed.npz \
    --image_folder example/church \
    --max_frames 286 \
    --mode windowed \
    --window_size 20 \
    --num_scale_frames 4 \
    --camera_iterations 1 \
    --dtype float16 \
    --port 8080
```

### From Your Own Video

```bash
# Extract frames from a video
ffmpeg -i your_video.mp4 -vf fps=10 frames/%06d.png

# Reconstruct in windowed mode
python demo_mlx.py \
    --weights checkpoints/lingbot-map-mlx-f16-fixed.npz \
    --image_folder frames/ \
    --mode windowed \
    --window_size 20 \
    --dtype float16 \
    --port 8080
```

### All Example Scenes

```bash
# Church (286 frames)
python demo_mlx.py --weights checkpoints/lingbot-map-mlx-f16-fixed.npz \
    --image_folder example/church --max_frames 286 --mode windowed \
    --window_size 20 --camera_iterations 1 --dtype float16 --port 8080

# Loop closure trajectory (237 frames)
python demo_mlx.py --weights checkpoints/lingbot-map-mlx-f16-fixed.npz \
    --image_folder example/loop --max_frames 237 --mode windowed \
    --window_size 20 --camera_iterations 1 --dtype float16 --port 8080

# Oxford outdoor (320 frames)
python demo_mlx.py --weights checkpoints/lingbot-map-mlx-f16-fixed.npz \
    --image_folder example/oxford --max_frames 320 --mode windowed \
    --window_size 20 --camera_iterations 1 --dtype float16 --port 8080

# University (324 frames)
python demo_mlx.py --weights checkpoints/lingbot-map-mlx-f16-fixed.npz \
    --image_folder example/university --max_frames 324 --mode windowed \
    --window_size 20 --camera_iterations 1 --dtype float16 --port 8080
```

---

## Configuration Reference

| Flag | Default | Description |
|------|---------|-------------|
| `--weights` | *required* | Path to MLX `.npz` weights file |
| `--image_folder` | *required* | Path to folder containing input images |
| `--max_frames` | `20` | Maximum number of frames to process |
| `--image_size` | `518` | Maximum image dimension (resized to be divisible by patch size) |
| `--mode` | `streaming` | Inference mode: `streaming` (single pass) or `windowed` (overlapping windows) |
| `--window_size` | `20` | Number of frames per window in windowed mode |
| `--num_scale_frames` | `4` | Number of bidirectional scale frames (processed first to establish reference) |
| `--camera_iterations` | `2` | Camera head refinement iterations (1 = faster, 4 = more accurate) |
| `--keyframe_interval` | `1` | Cache every N-th frame in the KV cache (higher = less memory per window) |
| `--dtype` | `float16` | Computation precision: `float16` (recommended) or `float32` |
| `--port` | `8080` | Viser 3D viewer port |
| `--conf_threshold` | `1.5` | Minimum confidence for displaying points in the viewer |
| `--downsample_factor` | `10` | Spatial downsampling factor for point cloud rendering |
| `--point_size` | `0.00001` | Point size in the 3D viewer |

### Performance Tuning Tips

| Setting | Effect |
|---------|--------|
| `--camera_iterations 1` | ~30% faster inference (default is 2) |
| `--keyframe_interval 2` | Halves KV cache growth per window |
| `--dtype float16` | Half memory vs float32, negligible quality difference |
| `--window_size 20` | Safe default for 16GB Macs |
| `--window_size 30` | Works on 16GB with `--keyframe_interval 2` |
| `--downsample_factor 20` | Faster viewer rendering with fewer points |

---

## Benchmark Results

All benchmarks run on **Apple M-series Mac with 16GB unified memory**.

**Configuration used across all runs:**

| Parameter | Value | Why |
|-----------|-------|-----|
| Mode | `windowed` | Constant memory for any video length |
| Window size | `20` | Safe for 16GB — uses ~6 GB peak |
| Scale frames | `4` | Bidirectional anchors for stable scale |
| Camera iterations | `1` | Fastest setting (skips 1 refinement pass) |
| Precision | `float16` | Half memory of float32, negligible quality loss |
| Confidence threshold | `1.5` | Filters unreliable points (occluded, textureless, sky) |
| Downsample factor | `10` | Every 10th point spatially for viewer performance |
| Input resolution | 518x294 | Auto-resized to 518px longest side, divisible by 14px patch |

> **Note on window size 20:** We use 20 as the default because it fits comfortably within 16GB unified memory (~6 GB peak). Increasing to 30 or 40 would produce **better cross-window alignment** (fewer seams, more context per window) but requires more memory. If you have 32GB+ RAM, try `--window_size 40` for improved reconstruction quality.

### Church Scene (286 frames)

```bash
python demo_mlx.py --weights checkpoints/lingbot-map-mlx-f16-fixed.npz \
    --image_folder example/church --max_frames 286 --mode windowed \
    --window_size 20 --num_scale_frames 4 --camera_iterations 1 --dtype float16
```

| Metric | Value |
|--------|-------|
| Total frames | 286 |
| Windows | 18 x 20 frames (4-frame overlap) |
| Total inference time | 957.6s (~16 min) |
| Average per window | ~53s |
| Throughput | 0.3 FPS |
| Depth range | [0.030, 9.349] |
| Depth median | 0.538 |
| Confidence range | [1.000, 38.236] |
| Points above conf threshold (> 1.5) | 77.9% |
| Peak memory | ~6 GB |

> **Reading the results:** The confidence threshold of 1.5 means 77.9% of all predicted depth pixels are considered reliable and rendered in the 3D viewer. The remaining 22.1% are low-confidence regions (sky, reflections, textureless walls) that would add noise to the point cloud. The depth median of 0.538 indicates most of the scene is at close-to-mid range, with the maximum depth reaching 9.35 (distant background elements).

### Memory Budget (16GB Mac, float16)

| Component | Size |
|-----------|------|
| Model weights | 2.3 GB |
| KV cache (20-frame window) | ~1.5 GB |
| Activations (1 frame) | ~0.5 GB |
| Images (20 frames) | ~0.2 GB |
| OS + system | ~4 GB |
| **Total** | **~8.5 GB** |
| **Available headroom** | **~7.5 GB** |

### Numerical Accuracy vs PyTorch

Compared on identical input, same checkpoint (float32):

| Output | PyTorch (CPU) | MLX (Apple Silicon) | Correlation |
|--------|--------------|---------------------|-------------|
| Depth range | [0.12, 1.43] | [0.12, 1.41] | 0.997 |
| Depth mean | 0.91 | 0.89 | — |
| Pose translation | [0.0022, 0.0015, -0.0014] | [0.0024, 0.0018, -0.0017] | 0.999 |
| Aggregator features | — | — | 0.995–0.999 |

---

## Architecture

```
Images (NHWC) -> DINOv2 ViT-L/14 Backbone -> Frame Blocks -> Global Blocks (KV Cache)
                                                                  |
                               Camera Head <-- Aggregated Tokens --> DPT Head
                                   |                                   |
                             Camera Poses                     Depth + Confidence
                                   |                                   |
                              Extrinsics  ----------------> 3D Point Cloud
```

### MLX vs PyTorch Implementation

| Aspect | Original (PyTorch/CUDA) | This Port (MLX) |
|--------|------------------------|-----------------|
| Hardware | NVIDIA GPU (CUDA required) | Apple Silicon (M1–M5) |
| Tensor layout | NCHW | NHWC (channels-last) |
| Conv2d weights | `(O, I, kH, kW)` | `(O, kH, kW, I)` |
| ConvTranspose2d weights | `(I, O, kH, kW)` | `(O, kH, kW, I)` |
| Attention backend | FlashInfer paged / PyTorch SDPA | MLX SDPA (`mx.fast.scaled_dot_product_attention`) |
| RoPE encoding | Complex numbers | Real-valued cos/sin rotation |
| KV cache | FlashInfer paged / dict | Dict-based per-window |
| Precision | bfloat16 / float16 | float16 (Apple Silicon native) |

### File Structure

```
lingbot_map_mlx/                  # MLX inference implementation
├── layers/
│   ├── attention.py              # SDPAAttention, CausalAttention
│   ├── block.py                  # Transformer blocks (SDPABlock, CameraBlock)
│   ├── rope.py                   # 2D/3D Rotary Position Embeddings
│   ├── patch_embed.py            # Conv2d patch embedding (NHWC layout)
│   ├── mlp.py                    # Feed-forward MLP
│   ├── swiglu_ffn.py             # SwiGLU variant
│   ├── drop_path.py              # Stochastic depth regularization
│   ├── layer_scale.py            # Learnable per-channel scaling
│   └── vision_transformer.py     # DINOv2 ViT-L/14 backbone
├── heads/
│   ├── camera_head.py            # Camera pose prediction (translation + quaternion + FOV)
│   ├── dpt_head.py               # Dense Prediction Transformer (depth + confidence)
│   ├── head_act.py               # Activation functions (exp, expp1, inv_log)
│   └── utils.py                  # Positional embeddings, UV grids
├── aggregator/
│   ├── base.py                   # AggregatorBase (feature processor)
│   └── stream.py                 # AggregatorStream (KV cache management)
├── models/
│   ├── gct_base.py               # GCTBase model
│   └── gct_stream.py             # GCTStream (streaming + windowed inference)
├── utils/
│   ├── rotation.py               # Quaternion <-> rotation matrix conversion
│   ├── pose_enc.py               # 9D pose encoding/decoding to camera matrices
│   └── geometry.py               # SE3 inverse, depth-to-3D unprojection
├── convert_weights.py            # PyTorch -> MLX weight converter
└── load_weights.py               # Weight loader with key mapping

lingbot_map/                      # Original PyTorch code (used for Viser 3D viewer)
```

---

## Credits

**All credit for the original model, architecture, training, and research goes to the [Robbyant Team](https://technology.robbyant.com/lingbot-map).**

This repository is an **unofficial MLX port** of [LingBot-Map](https://github.com/robbyant/lingbot-map). No model weights were retrained — the original weights are downloaded from the authors' [HuggingFace repository](https://huggingface.co/robbyant/lingbot-map) and converted to MLX format. This port only reimplements the inference pipeline.

> **Geometric Context Transformer for Streaming 3D Reconstruction**
>
> Lin-Zhuo Chen, Jian Gao, Yihang Chen, Ka Leong Cheng, Yipengjing Sun, Liangxiao Hu, Nan Xue, Xing Zhu, Yujun Shen, Yao Yao, Yinghao Xu
>
> [arXiv:2604.14141](https://arxiv.org/abs/2604.14141) | [Project Page](https://technology.robbyant.com/lingbot-map) | [Original Code](https://github.com/robbyant/lingbot-map)

```bibtex
@article{chen2026geometric,
  title={Geometric Context Transformer for Streaming 3D Reconstruction},
  author={Chen, Lin-Zhuo and Gao, Jian and Chen, Yihang and Cheng, Ka Leong
          and Sun, Yipengjing and Hu, Liangxiao and Xue, Nan and Zhu, Xing
          and Shen, Yujun and Yao, Yao and Xu, Yinghao},
  journal={arXiv preprint arXiv:2604.14141},
  year={2026}
}
```

### Acknowledgments

- [LingBot-Map](https://github.com/robbyant/lingbot-map) by Robbyant Team — original model and research
- [MLX](https://github.com/ml-explore/mlx) by Apple — ML framework for Apple Silicon
- [VGGT](https://github.com/facebookresearch/vggt) and [DINOv2](https://github.com/facebookresearch/dinov2) by Meta — foundational architectures
- [Viser](https://github.com/nerfstudio-project/viser) — interactive 3D viewer
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer) — attention kernels (original implementation)

## License

Same as the original: [Apache License 2.0](LICENSE.txt).
