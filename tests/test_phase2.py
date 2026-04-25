"""Phase 2 tests: attention + blocks."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import mlx.core as mx


def test_attention_batch():
    from lingbot_map_mlx.layers.attention import Attention

    attn = Attention(dim=64, num_heads=4, qk_norm=False)
    attn.eval()
    x = mx.random.normal((1, 16, 64))
    out = attn(x)
    assert out.shape == (1, 16, 64), f"Attention output shape wrong: {out.shape}"
    print("  Attention (batch): PASS")


def test_sdpa_attention_batch():
    from lingbot_map_mlx.layers.attention import SDPAAttention

    attn = SDPAAttention(dim=64, num_heads=4, qk_norm=True)
    attn.eval()
    x = mx.random.normal((1, 16, 64))
    out = attn(x)
    assert out.shape == (1, 16, 64), f"SDPAAttention batch output shape wrong: {out.shape}"
    print("  SDPAAttention (batch): PASS")


def test_sdpa_attention_streaming():
    from lingbot_map_mlx.layers.attention import SDPAAttention

    dim, heads, tpf = 64, 4, 8
    attn = SDPAAttention(
        dim=dim, num_heads=heads, qk_norm=True,
        kv_cache_sliding_window=4, kv_cache_scale_frames=2,
    )
    attn.eval()

    # Init KV cache
    kv_cache = {f"k_0": None, f"v_0": None}

    # Feed scale frames (2 frames as one batch)
    x_scale = mx.random.normal((1, tpf * 2, dim))
    out_scale = attn(x_scale, kv_cache=kv_cache, global_idx=0, num_frame_per_block=2)
    assert out_scale.shape == (1, tpf * 2, dim), f"Scale output shape: {out_scale.shape}"
    assert kv_cache["k_0"] is not None, "KV cache should be populated"
    assert kv_cache["k_0"].shape[2] == 2, f"Should have 2 cached frames, got {kv_cache['k_0'].shape[2]}"

    # Feed streaming frames one at a time
    for i in range(8):
        x_frame = mx.random.normal((1, tpf, dim))
        out = attn(x_frame, kv_cache=kv_cache, global_idx=0, num_frame_per_block=1)
        assert out.shape == (1, tpf, dim), f"Stream frame {i} shape: {out.shape}"
        mx.eval(out)

    # After 8 more frames (10 total), eviction should have happened
    # scale(2) + window(4) = 6 frames max in cache
    cached_frames = kv_cache["k_0"].shape[2]
    assert cached_frames <= 6, f"Expected <= 6 cached frames after eviction, got {cached_frames}"
    print("  SDPAAttention (streaming + eviction): PASS")


def test_causal_attention_streaming():
    from lingbot_map_mlx.layers.attention import CausalAttention

    dim, heads, tpf = 64, 4, 4
    attn = CausalAttention(
        dim=dim, num_heads=heads, qk_norm=True,
        kv_cache_sliding_window=4, kv_cache_scale_frames=2,
    )
    attn.eval()

    kv_cache = {f"k_0": None, f"v_0": None}

    # Stream frames
    for i in range(6):
        x = mx.random.normal((1, tpf, dim))
        out = attn(x, kv_cache=kv_cache, global_idx=0, num_frame_per_block=1)
        assert out.shape == (1, tpf, dim)
        mx.eval(out)

    print("  CausalAttention (streaming): PASS")


def test_block():
    from lingbot_map_mlx.layers.block import Block

    block = Block(dim=64, num_heads=4, mlp_ratio=4.0, init_values=0.01)
    block.eval()
    x = mx.random.normal((1, 16, 64))
    out = block(x)
    assert out.shape == (1, 16, 64), f"Block output shape: {out.shape}"
    print("  Block: PASS")


def test_sdpa_block_streaming():
    from lingbot_map_mlx.layers.block import SDPABlock

    dim, heads, tpf = 64, 4, 8
    block = SDPABlock(
        dim=dim, num_heads=heads, mlp_ratio=4.0, init_values=0.01, qk_norm=True,
        kv_cache_sliding_window=4, kv_cache_scale_frames=2,
    )
    block.eval()

    kv_cache = {f"k_0": None, f"v_0": None}

    # Scale frames
    x_scale = mx.random.normal((1, tpf * 2, dim))
    out = block(x_scale, kv_cache=kv_cache, global_idx=0, num_frame_per_block=2)
    assert out.shape == (1, tpf * 2, dim)

    # Streaming
    for i in range(4):
        x_frame = mx.random.normal((1, tpf, dim))
        out = block(x_frame, kv_cache=kv_cache, global_idx=0, num_frame_per_block=1)
        assert out.shape == (1, tpf, dim)
        mx.eval(out)

    print("  SDPABlock (streaming): PASS")


def test_camera_block():
    from lingbot_map_mlx.layers.block import CameraBlock

    dim, heads, tpf = 64, 4, 4
    block = CameraBlock(
        dim=dim, num_heads=heads, mlp_ratio=4.0, init_values=0.01,
        kv_cache_sliding_window=4, kv_cache_scale_frames=2,
    )
    block.eval()

    # Batch mode with full attention
    x = mx.random.normal((1, 16, dim))
    out = block(x, full_attention=True)
    assert out.shape == (1, 16, dim), f"CameraBlock batch shape: {out.shape}"

    # Streaming mode
    kv_cache = {f"k_0": None, f"v_0": None}
    for i in range(4):
        x_frame = mx.random.normal((1, tpf, dim))
        out = block(x_frame, kv_cache=kv_cache, global_idx=0, num_frame_per_block=1)
        assert out.shape == (1, tpf, dim)
        mx.eval(out)

    print("  CameraBlock (batch + streaming): PASS")


if __name__ == "__main__":
    print("Phase 2: Testing attention + blocks...")
    test_attention_batch()
    test_sdpa_attention_batch()
    test_sdpa_attention_streaming()
    test_causal_attention_streaming()
    test_block()
    test_sdpa_block_streaming()
    test_camera_block()
    print("\nAll Phase 2 tests PASSED!")
