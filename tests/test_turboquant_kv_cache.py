"""Unit tests for Google Research TurboQuant KV-Cache compression in VME-1.0."""

from __future__ import annotations

import torch

from architecture.turboquant_kv_cache import (
    TurboQuantCodec,
    TurboQuantDynamicCache,
    fwht_normalized,
    pack_codes,
    unpack_codes,
)


def test_fwht_exact_orthogonality_and_involution() -> None:
    torch.manual_seed(42)
    x = torch.randn(2, 4, 16, 256)
    rot = fwht_normalized(x)
    # Orthonormal: preserves L2 norm and is its own inverse
    assert torch.allclose(rot.norm(dim=-1), x.norm(dim=-1), atol=1e-4, rtol=1e-4)
    rec = fwht_normalized(rot)
    assert torch.allclose(rec, x, atol=1e-4, rtol=1e-4)


def test_bit_packing_roundtrip_1_2_3_4_bits() -> None:
    torch.manual_seed(7)
    for bits in (1, 2, 3, 4):
        high = 1 << bits
        codes = torch.randint(0, high, (2, 4, 10, 256), dtype=torch.uint8)
        packed = pack_codes(codes, bits)
        unpacked = unpack_codes(packed, bits, orig_dim=256)
        assert torch.equal(codes, unpacked)


def test_turboquant_3bit_compression_ratio_and_inner_product_fidelity() -> None:
    torch.manual_seed(123)
    # Typical Gemma-4 head_dim=256, 8 KV heads, 512 tokens in BF16
    k = torch.randn(1, 8, 512, 256, dtype=torch.bfloat16) * 2.5
    q = torch.randn(1, 8, 16, 256, dtype=torch.bfloat16)

    codec_k = TurboQuantCodec(bits=3, use_qjl=True, seed=2026)
    blk = codec_k.quantize(k, layer_idx=12)
    ratio = blk.bf16_equivalent_bytes() / blk.nbytes()
    # 3 bits/dim + 2x FP16 scalar norms over 256 dims -> ~5.0x compression
    assert ratio >= 4.7, f"Expected >=4.7x compression, got {ratio:.2f}x"

    k_hat = codec_k.dequantize(blk, layer_idx=12)
    assert k_hat.shape == k.shape
    assert k_hat.dtype == torch.bfloat16

    # Attention inner products <q, k_hat> closely track <q, k>
    exact_scores = torch.matmul(q.float(), k.float().transpose(-1, -2))
    approx_scores = torch.matmul(q.float(), k_hat.float().transpose(-1, -2))
    cos = torch.nn.functional.cosine_similarity(
        exact_scores.flatten().unsqueeze(0),
        approx_scores.flatten().unsqueeze(0),
    ).item()
    assert cos > 0.94, f"Expected high inner-product cosine similarity (>0.94), got {cos:.4f}"


def test_turboquant_dynamic_cache_isolated_pass1_pass2_memory_stats() -> None:
    torch.manual_seed(0)
    cache_p2 = TurboQuantDynamicCache(key_bits=3, value_bits=3, seed=2026)
    cache_p1 = TurboQuantDynamicCache(key_bits=3, value_bits=3, seed=52047)
    setattr(cache_p2, "_vme_pass1_core_cache", cache_p1)

    for step in range(3):
        seq = 32 if step == 0 else 1
        k_p1 = torch.randn(1, 4, seq, 256, dtype=torch.bfloat16) * 80.0  # Raw Prelude scale
        v_p1 = torch.randn(1, 4, seq, 256, dtype=torch.bfloat16) * 80.0
        k_p2 = torch.randn(1, 4, seq, 256, dtype=torch.bfloat16) * 1.0  # RMSNorm_loop scale
        v_p2 = torch.randn(1, 4, seq, 256, dtype=torch.bfloat16) * 1.0

        k1_out, _ = cache_p1.update(k_p1, v_p1, layer_idx=12)
        k2_out, _ = cache_p2.update(k_p2, v_p2, layer_idx=12)
        expected_len = 32 + step
        assert k1_out.shape[-2] == expected_len
        assert k2_out.shape[-2] == expected_len
        assert cache_p1.get_seq_length(12) == expected_len
        assert cache_p2.get_seq_length(12) == expected_len

    stats = cache_p2.memory_stats()
    assert stats["compression_ratio"] >= 4.7
    assert stats["compressed_bytes"] < stats["bf16_equivalent_bytes"] / 4.5
