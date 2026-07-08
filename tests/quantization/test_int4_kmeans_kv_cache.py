# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the k-means residual INT4 KV cache (saw-int4 ablation).

The cache stores the INT4-quantized (optionally BDR-rotated) residual
``x - c[cid]`` plus one int32 cluster id per slot; the packed attention
kernel adds the (rotated) centroid contribution back inside attention.

Run: pytest tests/quantization/test_int4_kmeans_kv_cache.py -v
"""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.ops.int4_per_token_head import (
    _reset_rotation_config_for_testing,
    rotate_kv_centroids,
)
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash_per_token_head_quant,
)
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from vllm.v1.kv_cache_interface import KVQuantMode

DEVICE_TYPE = current_platform.device_type

pytestmark = [
    pytest.mark.skipif(
        current_platform.is_cpu(),
        reason="k-means INT4 KV cache tests require GPU.",
    ),
]


@pytest.fixture
def rotation_env(monkeypatch):
    def _set(mode: str, order: int | None = None, rotate_v: bool | None = None):
        monkeypatch.setenv("VLLM_KV_ROTATION_MODE", mode)
        if order is not None:
            monkeypatch.setenv("VLLM_KV_HADAMARD_ORDER", str(order))
        if rotate_v is not None:
            monkeypatch.setenv("VLLM_KV_ROTATE_V", "1" if rotate_v else "0")
        _reset_rotation_config_for_testing()

    yield _set
    _reset_rotation_config_for_testing()


def _assign(x: torch.Tensor, centroids: torch.Tensor) -> torch.Tensor:
    """Nearest centroid over the flattened (H*d) token vector."""
    x_flat = x.reshape(x.shape[0], -1).float()
    c_flat = centroids.reshape(centroids.shape[0], -1)
    sqnorm = (c_flat**2).sum(-1)
    return (sqnorm[None, :] - 2.0 * (x_flat @ c_flat.t())).argmin(dim=1)


@pytest.mark.parametrize("n_clusters", [16, 512])
@pytest.mark.parametrize(
    "mode,order,rotate_v",
    [
        ("none", None, None),
        ("bdr", 16, False),
        ("bdr", 16, True),
    ],
    ids=["none", "bdr16-k", "bdr16-kv"],
)
@pytest.mark.parametrize("q_len,kv_len", [(1, 128), (64, 64)])
@torch.inference_mode()
def test_int4_kmeans_attention_e2e(
    rotation_env,
    n_clusters: int,
    mode: str,
    order: int | None,
    rotate_v: bool | None,
    q_len: int,
    kv_len: int,
):
    """Residual write + centroid add-back read vs bf16 attention on the
    original K/V.  Covers cluster counts beyond the uint8 range (512)."""
    torch.set_default_device(DEVICE_TYPE)
    set_random_seed(0)
    rotation_env(mode, order=order, rotate_v=rotate_v)

    num_heads, head_size, block_size = 4, 128, 16
    num_blocks = kv_len // block_size + 2
    scale = head_size**-0.5

    k_centroids = torch.randn(n_clusters, num_heads, head_size, dtype=torch.float32)
    v_centroids = torch.randn(n_clusters, num_heads, head_size, dtype=torch.float32)

    query = torch.randn(q_len, num_heads, head_size, dtype=torch.bfloat16)
    # K/V near their centroids: the residual is what INT4 must represent.
    k_true_cid = torch.randint(0, n_clusters, (kv_len,))
    v_true_cid = torch.randint(0, n_clusters, (kv_len,))
    key = (
        k_centroids[k_true_cid]
        + 0.3 * torch.randn(kv_len, num_heads, head_size)
    ).to(torch.bfloat16)
    value = (
        v_centroids[v_true_cid]
        + 0.3 * torch.randn(kv_len, num_heads, head_size)
    ).to(torch.bfloat16)

    # Write path: assign, residual-quantize via the kernel, scatter cids.
    k_cid = _assign(key, k_centroids).to(torch.int32)
    v_cid = _assign(value, v_centroids).to(torch.int32)
    k_residual = (key.float() - k_centroids[k_cid.long()]).to(torch.bfloat16)
    v_residual = (value.float() - v_centroids[v_cid.long()]).to(torch.bfloat16)

    key_cache_q = torch.zeros(
        num_blocks, block_size, num_heads, head_size // 2, dtype=torch.uint8
    )
    value_cache_q = torch.zeros_like(key_cache_q)
    k_scale_cache = torch.ones(num_blocks, block_size, num_heads, dtype=torch.float32)
    v_scale_cache = torch.ones_like(k_scale_cache)
    slot_mapping = torch.arange(kv_len, dtype=torch.long)

    triton_reshape_and_cache_flash_per_token_head_quant(
        k_residual,
        v_residual,
        key_cache_q,
        value_cache_q,
        k_scale_cache,
        v_scale_cache,
        slot_mapping,
        kv_quant_mode=KVQuantMode.INT4_PER_TOKEN_HEAD,
    )

    num_slots = num_blocks * block_size
    k_cluster_ids = torch.zeros(num_slots, dtype=torch.int32)
    v_cluster_ids = torch.zeros_like(k_cluster_ids)
    k_cluster_ids[slot_mapping] = k_cid
    v_cluster_ids[slot_mapping] = v_cid

    k_centroids_rot, v_centroids_rot = rotate_kv_centroids(k_centroids, v_centroids)

    # bf16 reference over the original (pre-residual) K/V.
    key_cache_ref = torch.zeros(
        num_blocks, block_size, num_heads, head_size, dtype=torch.bfloat16
    )
    value_cache_ref = torch.zeros_like(key_cache_ref)
    key_cache_ref.view(-1, num_heads, head_size)[slot_mapping] = key
    value_cache_ref.view(-1, num_heads, head_size)[slot_mapping] = value

    block_tables = torch.arange(num_blocks, dtype=torch.int32).unsqueeze(0)
    seq_threshold_3D = 0
    num_par_softmax_segments = 16
    head_size_padded = next_power_of_2(head_size)
    common = dict(
        cu_seqlens_q=torch.tensor([0, q_len], dtype=torch.int32),
        seqused_k=torch.tensor([kv_len], dtype=torch.int32),
        max_seqlen_q=q_len,
        max_seqlen_k=kv_len,
        softmax_scale=scale,
        causal=True,
        window_size=(-1, -1),
        block_table=block_tables,
        softcap=0,
        q_descale=None,
        k_descale=None,
        v_descale=None,
        seq_threshold_3D=seq_threshold_3D,
        num_par_softmax_segments=num_par_softmax_segments,
        softmax_segm_output=torch.empty(
            (
                seq_threshold_3D,
                num_heads,
                num_par_softmax_segments,
                head_size_padded,
            ),
            dtype=torch.float32,
        ),
        softmax_segm_max=torch.empty(
            (seq_threshold_3D, num_heads, num_par_softmax_segments),
            dtype=torch.float32,
        ),
        softmax_segm_expsum=torch.empty(
            (seq_threshold_3D, num_heads, num_par_softmax_segments),
            dtype=torch.float32,
        ),
    )

    output_q = torch.empty_like(query)
    unified_attention(
        q=query,
        k=key_cache_q,
        v=value_cache_q,
        out=output_q,
        kv_quant_mode=KVQuantMode.INT4_PER_TOKEN_HEAD,
        k_scale_cache=k_scale_cache,
        v_scale_cache=v_scale_cache,
        k_centroids=k_centroids_rot,
        v_centroids=v_centroids_rot,
        k_cluster_ids=k_cluster_ids,
        v_cluster_ids=v_cluster_ids,
        **common,
    )

    output_ref = torch.empty_like(query)
    unified_attention(
        q=query, k=key_cache_ref, v=value_cache_ref, out=output_ref, **common
    )

    rel_err = (output_q - output_ref).float().norm() / output_ref.float().norm()
    assert rel_err < 0.25, f"relative error {rel_err:.4f}"

    # Dropping the centroid term must decorrelate the result — proves the
    # kernel actually consumes the centroid tables.
    output_nocentroid = torch.empty_like(query)
    unified_attention(
        q=query,
        k=key_cache_q,
        v=value_cache_q,
        out=output_nocentroid,
        kv_quant_mode=KVQuantMode.INT4_PER_TOKEN_HEAD,
        k_scale_cache=k_scale_cache,
        v_scale_cache=v_scale_cache,
        **common,
    )
    rel_err_nc = (
        (output_nocentroid - output_ref).float().norm() / output_ref.float().norm()
    )
    assert rel_err_nc > rel_err, (
        f"centroid term had no effect: with={rel_err:.4f} without={rel_err_nc:.4f}"
    )
