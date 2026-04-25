"""Phase 5 tests: full model + utils integration."""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import mlx.core as mx


def test_rotation():
    from lingbot_map_mlx.utils.rotation import quat_to_mat, mat_to_quat

    # Identity quaternion (XYZW): [0, 0, 0, 1]
    q = mx.array([[0.0, 0.0, 0.0, 1.0]])
    R = quat_to_mat(q)
    assert R.shape == (1, 3, 3)
    expected = np.eye(3)
    assert np.allclose(np.array(R[0]), expected, atol=1e-5), f"Identity quat should give I, got {np.array(R[0])}"

    # Round-trip
    q_back = mat_to_quat(R)
    assert q_back.shape == (1, 4)
    # Quaternions may differ by sign
    assert np.allclose(np.abs(np.array(q_back)), np.abs(np.array(q)), atol=1e-4)

    # Batch test
    q_batch = mx.random.normal((4, 4))
    q_batch = q_batch / mx.sqrt((q_batch * q_batch).sum(-1, keepdims=True))
    R_batch = quat_to_mat(q_batch)
    assert R_batch.shape == (4, 3, 3)
    q_batch_back = mat_to_quat(R_batch)
    R_batch_back = quat_to_mat(q_batch_back)
    assert np.allclose(np.array(R_batch), np.array(R_batch_back), atol=1e-3)

    print("  rotation: PASS")


def test_pose_enc():
    from lingbot_map_mlx.utils.pose_enc import pose_encoding_to_extri_intri

    pose = mx.zeros((1, 4, 9))
    # Set quaternion to identity [0,0,0,1]
    pose = pose.at[:, :, 6].add(1.0)
    # Set FOV to reasonable values
    pose = pose.at[:, :, 7].add(1.0)
    pose = pose.at[:, :, 8].add(1.0)

    extri, intri = pose_encoding_to_extri_intri(pose, image_size_hw=(256, 256))
    assert extri.shape == (1, 4, 3, 4), f"extri shape: {extri.shape}"
    assert intri.shape == (1, 4, 3, 3), f"intri shape: {intri.shape}"

    print("  pose_enc: PASS")


def test_geometry():
    from lingbot_map_mlx.utils.geometry import closed_form_inverse_se3, closed_form_inverse_se3_general

    # Identity SE3
    eye = mx.eye(4)[None]  # (1, 4, 4)
    inv = closed_form_inverse_se3(eye)
    assert inv.shape == (1, 4, 4)
    assert np.allclose(np.array(inv), np.array(eye), atol=1e-5)

    # General version
    eye_batch = mx.broadcast_to(mx.eye(4), (2, 3, 4, 4))
    inv_g = closed_form_inverse_se3_general(eye_batch)
    assert inv_g.shape == (2, 3, 4, 4)

    print("  geometry: PASS")


def test_gct_stream_small():
    """Test GCTStream with tiny model dimensions."""
    from lingbot_map_mlx.models.gct_stream import GCTStream

    model = GCTStream(
        img_size=56, patch_size=14, embed_dim=64,
        patch_embed='dinov2_vitl14_reg',
        enable_camera=True, enable_depth=False,
        enable_point=False, enable_local_point=False,
        kv_cache_sliding_window=4, kv_cache_scale_frames=2,
        camera_num_iterations=1, enable_3d_rope=False,
    )
    model.eval()

    # Single forward (batch mode)
    images = mx.random.normal((1, 2, 56, 56, 3)) * 0.1 + 0.5
    out = model(images, num_frame_per_block=2)
    assert "pose_enc" in out, "Should have pose_enc"
    assert out["pose_enc"].shape == (1, 2, 9), f"pose_enc shape: {out['pose_enc'].shape}"

    print("  GCTStream (single forward): PASS")


def test_gct_stream_streaming():
    """Test streaming inference."""
    from lingbot_map_mlx.models.gct_stream import GCTStream

    model = GCTStream(
        img_size=56, patch_size=14, embed_dim=64,
        patch_embed='dinov2_vitl14_reg',
        enable_camera=True, enable_depth=False,
        enable_point=False, enable_local_point=False,
        kv_cache_sliding_window=4, kv_cache_scale_frames=2,
        camera_num_iterations=1, enable_3d_rope=False,
    )
    model.eval()

    # Streaming inference
    images = mx.random.normal((1, 6, 56, 56, 3)) * 0.1 + 0.5
    preds = model.inference_streaming(images, num_scale_frames=2, keyframe_interval=1)

    assert "pose_enc" in preds
    assert preds["pose_enc"].shape == (1, 6, 9), f"pose_enc shape: {preds['pose_enc'].shape}"

    print("  GCTStream (streaming): PASS")


if __name__ == "__main__":
    print("Phase 5: Testing full model + utils...")
    test_rotation()
    test_pose_enc()
    test_geometry()
    test_gct_stream_small()
    test_gct_stream_streaming()
    print("\nAll Phase 5 tests PASSED!")
