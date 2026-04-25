"""Phase 4 tests: aggregator."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import mlx.core as mx


def test_aggregator_stream_batch():
    """Test AggregatorStream in batch mode (no KV cache)."""
    from lingbot_map_mlx.aggregator.stream import AggregatorStream

    # Small model for testing
    from lingbot_map_mlx.layers.block import Block
    agg = AggregatorStream(
        img_size=56, patch_size=14, embed_dim=64, depth=2,
        num_heads=4, num_register_tokens=4,
        block_fn=Block,
        qk_norm=True, init_values=0.01,
        kv_cache_sliding_window=4, kv_cache_scale_frames=2,
        enable_3d_rope=False,
    )
    agg.eval()

    # Input: (B, S, H, W, C) NHWC
    images = mx.random.normal((1, 2, 56, 56, 3))
    output_list, patch_start_idx = agg(images, num_frame_per_block=2)

    # Should have depth * aa_block_size outputs (2 * 1 = 2)
    assert len(output_list) == 2, f"Expected 2 outputs, got {len(output_list)}"
    B, S = 1, 2
    P = patch_start_idx + (56 // 14) * (56 // 14)  # 6 + 16 = 22
    C = 64
    assert output_list[0].shape == (B, S, P, 2 * C), f"Output shape: {output_list[0].shape}"
    assert patch_start_idx == 6, f"patch_start_idx: {patch_start_idx}"

    print("  AggregatorStream (batch): PASS")


def test_aggregator_stream_streaming():
    """Test AggregatorStream in streaming mode with KV cache."""
    from lingbot_map_mlx.aggregator.stream import AggregatorStream

    agg = AggregatorStream(
        img_size=56, patch_size=14, embed_dim=64, depth=2,
        num_heads=4, num_register_tokens=4,
        qk_norm=True, init_values=0.01,
        kv_cache_sliding_window=4, kv_cache_scale_frames=2,
        enable_3d_rope=False,
    )
    agg.eval()

    # Phase 1: Scale frames
    scale_images = mx.random.normal((1, 2, 56, 56, 3))
    out1, psi = agg(scale_images, num_frame_per_block=2, num_frame_for_scale=2)
    assert len(out1) > 0
    mx.eval(out1[0])

    # Verify KV cache populated
    assert agg.kv_cache["k_0"] is not None, "KV cache should be populated after scale frames"

    # Phase 2: Stream single frames
    for i in range(4):
        frame = mx.random.normal((1, 1, 56, 56, 3))
        out, _ = agg(frame, num_frame_per_block=1, num_frame_for_scale=2)
        assert out[0].shape[1] == 1, f"Stream frame should have S=1"
        mx.eval(out[0])

    print("  AggregatorStream (streaming): PASS")


def test_aggregator_clean_cache():
    from lingbot_map_mlx.aggregator.stream import AggregatorStream

    agg = AggregatorStream(
        img_size=56, patch_size=14, embed_dim=64, depth=2,
        num_heads=4, num_register_tokens=4,
        qk_norm=True, init_values=0.01,
        kv_cache_sliding_window=4, kv_cache_scale_frames=2,
    )
    agg.eval()

    # Feed some frames
    images = mx.random.normal((1, 2, 56, 56, 3))
    agg(images, num_frame_per_block=2)
    assert agg.kv_cache["k_0"] is not None

    # Clean
    agg.clean_kv_cache()
    assert agg.kv_cache["k_0"] is None
    assert agg.total_frames_processed == 0

    print("  AggregatorStream (clean cache): PASS")


if __name__ == "__main__":
    print("Phase 4: Testing aggregator...")
    test_aggregator_stream_batch()
    test_aggregator_stream_streaming()
    test_aggregator_clean_cache()
    print("\nAll Phase 4 tests PASSED!")
