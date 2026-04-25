"""Phase 3 tests: prediction heads."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import mlx.core as mx


def test_head_act():
    from lingbot_map_mlx.heads.head_act import activate_pose, activate_head, inverse_log_transform

    # activate_pose
    pose = mx.random.normal((2, 4, 9))
    out = activate_pose(pose, trans_act="linear", quat_act="linear", fl_act="relu")
    assert out.shape == (2, 4, 9)
    # FL (last 2) should be >= 0 due to relu
    assert float(out[..., 7:].min()) >= 0.0

    # inverse_log_transform
    y = mx.array([-1.0, 0.0, 1.0, 2.0])
    t = inverse_log_transform(y)
    assert t.shape == (4,)

    # activate_head — NHWC input
    out_tensor = mx.random.normal((4, 8, 8, 4))  # (BS, H, W, C=4)
    pts3d, conf = activate_head(out_tensor, activation="inv_log", conf_activation="expp1")
    assert pts3d.shape == (4, 8, 8, 3), f"pts3d shape: {pts3d.shape}"
    assert conf.shape == (4, 8, 8), f"conf shape: {conf.shape}"
    assert float(conf.min()) > 0.0, "expp1 confidence should be > 0"

    print("  head_act: PASS")


def test_utils():
    from lingbot_map_mlx.heads.utils import create_uv_grid, position_grid_to_embed, make_sincos_pos_embed

    grid = create_uv_grid(8, 6)
    assert grid.shape == (6, 8, 2), f"UV grid shape: {grid.shape}"

    embed = position_grid_to_embed(grid, embed_dim=64)
    assert embed.shape == (6, 8, 64), f"pos embed shape: {embed.shape}"

    pos = mx.arange(10).astype(mx.float32)
    sincos = make_sincos_pos_embed(32, pos)
    assert sincos.shape == (10, 32), f"sincos shape: {sincos.shape}"

    print("  utils: PASS")


def test_camera_head():
    from lingbot_map_mlx.heads.camera_head import CameraHead

    dim = 128
    head = CameraHead(dim_in=dim, trunk_depth=2, num_heads=4, init_values=0.01)
    head.eval()

    # aggregated_tokens_list: list of (B, S, P, 2C)
    tokens = mx.random.normal((1, 4, 8, dim))
    out = head([tokens], num_iterations=2)
    assert len(out) == 2, f"Expected 2 iterations, got {len(out)}"
    assert out[0].shape == (1, 4, 9), f"Pose shape: {out[0].shape}"
    print("  CameraHead: PASS")


def test_camera_causal_head():
    from lingbot_map_mlx.heads.camera_head import CameraCausalHead

    dim = 128
    head = CameraCausalHead(
        dim_in=dim, trunk_depth=2, num_heads=4, init_values=0.01,
        num_iterations=2, kv_cache_sliding_window=4, kv_cache_scale_frames=2,
        enable_3d_rope=False,
    )
    head.eval()

    # Batch mode (no causal)
    tokens = mx.random.normal((1, 4, 8, dim))
    out = head([tokens], num_iterations=2)
    assert len(out) == 2
    assert out[0].shape == (1, 4, 9)

    # Causal streaming
    head.clean_kv_cache()
    # Scale frames
    scale_tokens = mx.random.normal((1, 2, 8, dim))
    out_scale = head([scale_tokens], num_iterations=2, causal_inference=True, num_frame_per_block=2)
    assert out_scale[0].shape == (1, 2, 9)
    mx.eval(out_scale[0])

    # Stream one frame
    frame_tokens = mx.random.normal((1, 1, 8, dim))
    out_frame = head([frame_tokens], num_iterations=2, causal_inference=True, num_frame_per_block=1)
    assert out_frame[0].shape == (1, 1, 9)

    print("  CameraCausalHead: PASS")


def test_dpt_head():
    from lingbot_map_mlx.heads.dpt_head import DPTHead

    dim_in = 64
    patch_size = 14
    H, W = 56, 56
    B, S = 1, 2
    patch_h, patch_w = H // patch_size, W // patch_size
    num_patches = patch_h * patch_w
    patch_start_idx = 6

    head = DPTHead(
        dim_in=dim_in, patch_size=patch_size, output_dim=4,
        activation="inv_log", conf_activation="expp1",
        features=32, out_channels=[32, 64, 64, 64],
        pos_embed=False,
    )
    head.eval()

    # aggregated_tokens_list: (B, S, patch_start_idx + num_patches, dim_in)
    total_tokens = patch_start_idx + num_patches
    tokens_list = [mx.random.normal((B, S, total_tokens, dim_in)) for _ in range(4)]

    # images: (B, S, H, W, C) NHWC
    images = mx.random.normal((B, S, H, W, 3))

    preds, conf = head(tokens_list, images, patch_start_idx=patch_start_idx)
    assert preds.shape[0] == B and preds.shape[1] == S, f"preds batch/seq: {preds.shape}"
    assert preds.shape[-1] == 3, f"preds should have 3 channels (XYZ), got {preds.shape[-1]}"
    assert conf.shape[0] == B and conf.shape[1] == S, f"conf batch/seq: {conf.shape}"

    print("  DPTHead: PASS")


if __name__ == "__main__":
    print("Phase 3: Testing prediction heads...")
    test_head_act()
    test_utils()
    test_camera_head()
    test_camera_causal_head()
    test_dpt_head()
    print("\nAll Phase 3 tests PASSED!")
