import pytest

torch = pytest.importorskip("torch")

from shared.tensor_compress import balanced_factors, compress_lora_delta  # noqa: E402


def test_balanced_factors_product_equals_n():
    for n in (16, 64, 100, 5120, 97):  # 97 is prime -> forced lopsided split
        factors = balanced_factors(n, num_factors=2)
        prod = 1
        for f in factors:
            prod *= f
        assert prod == n


def test_balanced_factors_prefers_square_ish_split():
    # 5120 = 64 * 80 is far more balanced than the trivial (1, 5120)
    factors = balanced_factors(5120, num_factors=2)
    assert max(factors) - min(factors) < 5120 - 1


def test_balanced_factors_three_way():
    factors = balanced_factors(64, num_factors=3)
    prod = 1
    for f in factors:
        prod *= f
    assert prod == 64
    assert len(factors) == 3


def test_compress_reconstructs_true_low_tt_rank_data_near_exactly():
    # NOTE: ordinary matrix rank does NOT transfer to TT-rank after the
    # reshape/interleave TT-SVD operates on — a rank-2 matrix can need a much
    # higher TT-rank once its data is redistributed across the factored axes.
    # The real, provable guarantee is the other direction: data that genuinely
    # HAS a low TT-rank structure (built here from a rank-R bond directly) must
    # be recovered almost exactly when compressed at rank >= R.
    torch.manual_seed(0)
    result = compress_lora_delta(torch.randn(64, 64), num_factors=2, max_rank=3, eps=None)
    low_rank_delta = result.reconstruct()  # exactly TT-rank-3 by construction
    recompressed = compress_lora_delta(low_rank_delta, num_factors=2, max_rank=3, eps=None)
    assert recompressed.relative_frobenius_error < 1e-3


def test_compress_reports_smaller_param_count_than_dense():
    torch.manual_seed(1)
    delta = torch.randn(64, 64)
    result = compress_lora_delta(delta, num_factors=2, max_rank=4, eps=None)
    assert result.tt_params < result.original_params
    assert result.compression_ratio > 1.0


def test_compress_error_shrinks_as_rank_increases():
    torch.manual_seed(2)
    delta = torch.randn(64, 64)
    low_rank = compress_lora_delta(delta, num_factors=2, max_rank=2, eps=None)
    high_rank = compress_lora_delta(delta, num_factors=2, max_rank=32, eps=None)
    assert high_rank.relative_frobenius_error <= low_rank.relative_frobenius_error


def test_compress_full_rank_reconstructs_exactly():
    torch.manual_seed(3)
    delta = torch.randn(32, 32)
    result = compress_lora_delta(delta, num_factors=2, max_rank=None, eps=None)
    assert result.relative_frobenius_error < 1e-4


def test_compress_handles_non_square_lora_shape():
    # Realistic LoRA delta shape: out_dim != in_dim (e.g. MLP up-projection).
    torch.manual_seed(4)
    delta = torch.randn(80, 64)
    result = compress_lora_delta(delta, num_factors=2, max_rank=8, eps=None)
    assert result.original_shape == (80, 64)
    approx = result.reconstruct()
    assert approx.shape == (80, 64)


def test_compress_eps_trades_off_size_against_error():
    # A looser (larger) eps must never do BETTER on both axes than a tighter
    # one — it should end up smaller-or-equal in params and worse-or-equal in
    # error. (On a small near-full-rank matrix, TT overhead can mean eps=0
    # effectively doesn't shrink below the dense size at all — that's honest
    # behavior, not a bug, so this test checks the tradeoff direction, not an
    # absolute compression guarantee.)
    torch.manual_seed(5)
    delta = torch.randn(64, 64)
    loose = compress_lora_delta(delta, num_factors=2, max_rank=None, eps=0.5)
    tight = compress_lora_delta(delta, num_factors=2, max_rank=None, eps=1e-6)
    assert loose.tt_params <= tight.tt_params
    assert loose.relative_frobenius_error >= tight.relative_frobenius_error
