"""Phase 1 tests: verify all leaf layers produce correct outputs."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import mlx.core as mx

# ── 1. DropPath ──────────────────────────────────────────────────────────────

def test_drop_path():
    from lingbot_map_mlx.layers.drop_path import DropPath, drop_path

    x = mx.ones((4, 8, 16))

    # Eval mode: identity
    dp = DropPath(0.5)
    dp.eval()
    out = dp(x)
    assert np.allclose(np.array(out), np.array(x)), "DropPath eval should be identity"

    # Zero drop prob: identity
    out2 = drop_path(x, 0.0, training=True)
    assert np.allclose(np.array(out2), np.array(x)), "drop_prob=0 should be identity"

    # Non-zero drop prob, training: output should differ (stochastic)
    dp.train()
    out3 = dp(x)
    assert out3.shape == x.shape, "DropPath should preserve shape"
    print("  DropPath: PASS")


# ── 2. LayerScale ────────────────────────────────────────────────────────────

def test_layer_scale():
    from lingbot_map_mlx.layers.layer_scale import LayerScale

    ls = LayerScale(dim=16, init_values=0.01)
    x = mx.ones((2, 8, 16))
    out = ls(x)
    expected = np.ones((2, 8, 16)) * 0.01
    assert np.allclose(np.array(out), expected, atol=1e-6), "LayerScale should scale by init_values"
    print("  LayerScale: PASS")


# ── 3. Mlp ───────────────────────────────────────────────────────────────────

def test_mlp():
    from lingbot_map_mlx.layers.mlp import Mlp

    mlp = Mlp(in_features=32, hidden_features=64, out_features=32)
    mlp.eval()
    x = mx.random.normal((2, 8, 32))
    out = mlp(x)
    assert out.shape == (2, 8, 32), f"Mlp output shape wrong: {out.shape}"
    print("  Mlp: PASS")


# ── 4. SwiGLUFFN / SwiGLUFFNFused ───────────────────────────────────────────

def test_swiglu():
    from lingbot_map_mlx.layers.swiglu_ffn import SwiGLUFFN, SwiGLUFFNFused

    ffn = SwiGLUFFN(in_features=32, hidden_features=64, out_features=32)
    x = mx.random.normal((2, 8, 32))
    out = ffn(x)
    assert out.shape == (2, 8, 32), f"SwiGLUFFN output shape wrong: {out.shape}"

    fused = SwiGLUFFNFused(in_features=32, hidden_features=64, out_features=32)
    out2 = fused(x)
    assert out2.shape == (2, 8, 32), f"SwiGLUFFNFused output shape wrong: {out2.shape}"
    print("  SwiGLUFFN: PASS")


# ── 5. PatchEmbed ────────────────────────────────────────────────────────────

def test_patch_embed():
    from lingbot_map_mlx.layers.patch_embed import PatchEmbed

    pe = PatchEmbed(img_size=224, patch_size=16, in_chans=3, embed_dim=768)
    # MLX uses NHWC
    x = mx.random.normal((1, 224, 224, 3))
    out = pe(x)
    expected_patches = (224 // 16) * (224 // 16)  # 196
    assert out.shape == (1, expected_patches, 768), f"PatchEmbed output shape wrong: {out.shape}"

    # Test non-square
    pe2 = PatchEmbed(img_size=(378, 518), patch_size=14, in_chans=3, embed_dim=1024)
    x2 = mx.random.normal((1, 378, 518, 3))
    out2 = pe2(x2)
    expected = (378 // 14) * (518 // 14)  # 27 * 37 = 999
    assert out2.shape == (1, expected, 1024), f"PatchEmbed non-square wrong: {out2.shape}"
    print("  PatchEmbed: PASS")


# ── 6. RoPE ──────────────────────────────────────────────────────────────────

def test_position_getter():
    from lingbot_map_mlx.layers.rope import PositionGetter

    pg = PositionGetter()
    pos = pg(batch_size=2, height=3, width=4)
    assert pos.shape == (2, 12, 2), f"PositionGetter shape wrong: {pos.shape}"
    # First position should be (0, 0), last should be (2, 3)
    p = np.array(pos[0])
    assert p[0, 0] == 0 and p[0, 1] == 0, "First pos should be (0,0)"
    assert p[-1, 0] == 2 and p[-1, 1] == 3, "Last pos should be (2,3)"
    print("  PositionGetter: PASS")


def test_rotary_2d():
    from lingbot_map_mlx.layers.rope import RotaryPositionEmbedding2D, PositionGetter

    rope = RotaryPositionEmbedding2D(frequency=100.0)
    pg = PositionGetter()

    B, H, N, D = 2, 8, 12, 64
    tokens = mx.random.normal((B, H, N, D))
    positions = pg(B, 3, 4)  # 3*4 = 12

    out = rope(tokens, positions)
    assert out.shape == tokens.shape, f"RoPE2D output shape wrong: {out.shape}"
    # Output should differ from input (rotation applied)
    assert not np.allclose(np.array(out), np.array(tokens), atol=1e-3), "RoPE should change tokens"
    print("  RotaryPositionEmbedding2D: PASS")


def test_apply_rotary_emb():
    from lingbot_map_mlx.layers.rope import apply_rotary_emb, get_1d_rotary_pos_embed

    B, H, S, D = 1, 4, 8, 64
    x = mx.random.normal((B, H, S, D))

    cos, sin = get_1d_rotary_pos_embed(D, S, theta=10000.0, use_real=True, repeat_interleave_real=True)
    # Reshape for broadcast: (1, 1, S, D)
    cos = cos[None, :, :]  # (1, S, D)
    sin = sin[None, :, :]
    cos = cos[:, None, :, :]  # (1, 1, S, D)
    sin = sin[:, None, :, :]

    out = apply_rotary_emb(x, (cos, sin))
    assert out.shape == x.shape, f"apply_rotary_emb shape wrong: {out.shape}"
    assert not np.allclose(np.array(out), np.array(x), atol=1e-3), "RoPE should change input"
    print("  apply_rotary_emb: PASS")


def test_wan_rotary_3d():
    from lingbot_map_mlx.layers.rope import WanRotaryPosEmbed

    rope3d = WanRotaryPosEmbed(
        attention_head_dim=64,
        patch_size=(1, 14, 14),
        max_seq_len=128,
        fhw_dim=[20, 22, 22],
    )

    # Non-causal: 4 frames, 3x4 patches, 6 special tokens
    cos, sin = rope3d(ppf=4, pph=3, ppw=4, patch_start_idx=6)
    expected_tokens = 4 * (6 + 3 * 4)  # 4 * 18 = 72
    # head_dim=64, with repeat_interleave the last dim stays 64 (20+22+22 = 64)
    assert cos.shape == (1, 1, expected_tokens, 64), f"WanRoPE cos shape wrong: {cos.shape}"
    assert sin.shape == (1, 1, expected_tokens, 64), f"WanRoPE sin shape wrong: {sin.shape}"

    # Causal: f_start=2, f_end=4
    cos2, sin2 = rope3d(ppf=4, pph=3, ppw=4, patch_start_idx=6, f_start=2, f_end=4)
    expected_tokens2 = 2 * (6 + 3 * 4)  # 2 * 18 = 36
    assert cos2.shape == (1, 1, expected_tokens2, 64), f"WanRoPE causal cos shape wrong: {cos2.shape}"
    print("  WanRotaryPosEmbed: PASS")


# ── Run all ──────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Phase 1: Testing leaf layers...")
    test_drop_path()
    test_layer_scale()
    test_mlp()
    test_swiglu()
    test_patch_embed()
    test_position_getter()
    test_rotary_2d()
    test_apply_rotary_emb()
    test_wan_rotary_3d()
    print("\nAll Phase 1 tests PASSED!")
