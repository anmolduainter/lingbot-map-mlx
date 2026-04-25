"""MLX demo: streaming 3D reconstruction with original author's viewer.

Usage:
    conda activate lingbot-mlx
    python demo_mlx.py --weights checkpoints/lingbot-map-mlx-f16-fixed.npz \
        --image_folder example/church --max_frames 20
"""

import argparse
import glob
import os
import time

import numpy as np
from PIL import Image
import mlx.core as mx

from lingbot_map_mlx.models.gct_stream import GCTStream
from lingbot_map_mlx.load_weights import load_weights
from lingbot_map_mlx.utils.pose_enc import pose_encoding_to_extri_intri
from lingbot_map_mlx.utils.geometry import closed_form_inverse_se3_general


def load_and_preprocess_images(image_folder, image_size=518, patch_size=14, max_frames=None):
    exts = ('.jpg', '.png', '.jpeg')
    paths = sorted([p for p in glob.glob(os.path.join(image_folder, '*'))
                    if os.path.splitext(p)[1].lower() in exts])
    if max_frames:
        paths = paths[:max_frames]

    sample = Image.open(paths[0])
    orig_w, orig_h = sample.size
    scale = image_size / max(orig_w, orig_h)
    new_w = (int(orig_w * scale) // patch_size) * patch_size
    new_h = (int(orig_h * scale) // patch_size) * patch_size
    print(f"Loading {len(paths)} images: {orig_w}x{orig_h} -> {new_w}x{new_h}")

    images = []
    for p in paths:
        img = Image.open(p).convert('RGB').resize((new_w, new_h), Image.LANCZOS)
        images.append(np.array(img, dtype=np.float32) / 255.0)

    return mx.array(np.stack(images)[None]), (new_h, new_w), paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True)
    parser.add_argument("--image_folder", type=str, required=True)
    parser.add_argument("--max_frames", type=int, default=20)
    parser.add_argument("--image_size", type=int, default=518)
    parser.add_argument("--num_scale_frames", type=int, default=4)
    parser.add_argument("--camera_iterations", type=int, default=2)
    parser.add_argument("--keyframe_interval", type=int, default=1)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--conf_threshold", type=float, default=1.5)
    parser.add_argument("--downsample_factor", type=int, default=10)
    parser.add_argument("--point_size", type=float, default=0.00001)
    parser.add_argument("--dtype", type=str, default="float16", choices=["float16", "float32"])
    parser.add_argument("--mode", type=str, default="streaming", choices=["streaming", "windowed"])
    parser.add_argument("--window_size", type=int, default=20, help="Frames per window (windowed mode)")
    args = parser.parse_args()

    print("=" * 60)
    print("LingBot-Map MLX — 3D Reconstruction on Apple Silicon")
    print("=" * 60)

    images_mx, (H, W), paths = load_and_preprocess_images(
        args.image_folder, image_size=args.image_size, max_frames=args.max_frames)
    S = images_mx.shape[1]

    print("\nCreating model...")
    model = GCTStream(
        img_size=args.image_size, patch_size=14, embed_dim=1024,
        enable_camera=True, enable_depth=True,
        enable_point=False, enable_local_point=False,
        kv_cache_sliding_window=64,
        kv_cache_scale_frames=min(args.num_scale_frames, S),
        camera_num_iterations=args.camera_iterations,
        enable_3d_rope=True, enable_camera_3d_rope=True, max_frame_num=1024)
    model.eval()

    print("Loading weights...")
    load_weights(model, args.weights, verbose=True)

    if args.dtype == "float16":
        from mlx.utils import tree_map
        model.update(tree_map(
            lambda x: x.astype(mx.float16) if isinstance(x, mx.array) and x.dtype == mx.float32 else x,
            model.parameters()))
        images_mx = images_mx.astype(mx.float16)
        print("Cast model to float16")

    print(f"\nRunning {args.mode} inference ({S} frames)...")
    t0 = time.time()
    if args.mode == "windowed":
        predictions = model.inference_windowed(
            images_mx, window_size=args.window_size,
            num_scale_frames=min(args.num_scale_frames, S),
            keyframe_interval=args.keyframe_interval)
    else:
        predictions = model.inference_streaming(
            images_mx, num_scale_frames=min(args.num_scale_frames, S),
            keyframe_interval=args.keyframe_interval)
    for v in predictions.values():
        if isinstance(v, mx.array):
            mx.eval(v)
    elapsed = time.time() - t0
    print(f"Inference: {S} frames in {elapsed:.1f}s ({S/elapsed:.1f} FPS)")

    # Post-process
    print("\nPost-processing...")
    extri_w2c, intri = pose_encoding_to_extri_intri(
        predictions['pose_enc'], image_size_hw=(H, W))
    top = extri_w2c
    bottom = mx.zeros((*extri_w2c.shape[:-2], 1, 4))
    bottom = bottom.at[..., 0, 3].add(1.0)
    e4x4 = mx.concatenate([top, bottom], axis=-2)
    c2w = closed_form_inverse_se3_general(e4x4)
    extri_c2w = c2w[..., :3, :4]

    # Build pred_dict for original viewer: images (S,3,H,W), depth, conf, extrinsic, intrinsic
    images_np = np.array(predictions['images'][0])  # (S, H, W, 3)
    vis_preds = {
        'images': images_np.transpose(0, 3, 1, 2),  # (S, 3, H, W)
        'depth': np.array(predictions['depth'][0]),
        'depth_conf': np.array(predictions['depth_conf'][0]),
        'extrinsic': np.array(extri_c2w[0]),
        'intrinsic': np.array(intri[0]),
    }

    d, c = vis_preds['depth'], vis_preds['depth_conf']
    print(f"Depth: [{d.min():.3f}, {d.max():.3f}], median={np.median(d):.3f}")
    print(f"Conf: [{c.min():.3f}, {c.max():.3f}], {(c>1.5).mean()*100:.1f}% > 1.5")

    from lingbot_map.vis import PointCloudViewer
    viewer = PointCloudViewer(
        pred_dict=vis_preds, port=args.port,
        vis_threshold=args.conf_threshold,
        downsample_factor=args.downsample_factor,
        point_size=args.point_size)
    print(f"\n3D viewer at http://localhost:{args.port}")
    viewer.run()


if __name__ == "__main__":
    main()
