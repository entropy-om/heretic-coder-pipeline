import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from shared.tensor_compress import balanced_factors, compress_lora_delta  # noqa: E402
from shared.tt_lora import TTLinear, init_tt_cores, tt_forward  # noqa: E402


def test_tt_forward_matches_dense_reconstruction():
    # Cross-check against the already-verified reconstruction path in
    # tensor_compress.py: build cores via compress_lora_delta (which we know
    # reconstructs correctly per its own test suite), then confirm applying
    # those SAME cores to a random vector via tt_forward matches multiplying
    # by the dense matrix compress_lora_delta.reconstruct() returns.
    #
    # tensor_compress.py stores cores with a MERGED (row*col) middle axis
    # (simplest for its own SVD/reconstruct bookkeeping); tt_forward expects
    # the unmerged (row, col) 4D "MPO" form — split it out the same way
    # TTCompressionResult.reconstruct() does internally.
    torch.manual_seed(0)
    dense = torch.randn(64, 80)  # (out_dim, in_dim), non-square on purpose
    result = compress_lora_delta(dense, num_factors=2, max_rank=None, eps=None)
    approx_dense = result.reconstruct()
    mpo_cores = [
        c.reshape(c.shape[0], m, n, c.shape[-1])
        for c, m, n in zip(result.cores, result.row_shape, result.col_shape)
    ]

    x = torch.randn(5, 80)  # batch of 5, in_dim=80
    expected = x @ approx_dense.T
    got = tt_forward(x, mpo_cores)
    assert got.shape == expected.shape == (5, 64)
    assert torch.allclose(got, expected, atol=1e-3, rtol=1e-3)


def test_tt_forward_preserves_batch_shape():
    torch.manual_seed(1)
    row_shape, col_shape = (4, 4), (4, 4)  # out=16, in=16
    cores = init_tt_cores(row_shape, col_shape, rank=3)
    x = torch.randn(2, 3, 16)  # extra leading batch dim
    out = tt_forward(x, list(cores))
    assert out.shape == (2, 3, 16)


def test_zero_init_last_core_makes_adapter_a_no_op():
    torch.manual_seed(2)
    base = nn.Linear(16, 16, bias=False)
    adapter = TTLinear(base, in_features=16, out_features=16, num_factors=2, rank=4)
    x = torch.randn(3, 16)
    assert torch.allclose(adapter(x), base(x), atol=1e-6)


def test_gradients_flow_after_first_update():
    # Zero-initializing only the LAST core means, on the very first backward
    # pass, every core BEFORE it sees an exactly-zero gradient — the same
    # well-known property standard LoRA has at init (dL/dA = 0 when B = 0,
    # since B multiplies A's contribution last; only B gets signal on step 1).
    # This is correct, not a bug: verify it explicitly, then confirm gradient
    # flow reaches every core once training has actually started.
    torch.manual_seed(3)
    base = nn.Linear(16, 16, bias=False)
    adapter = TTLinear(base, in_features=16, out_features=16, num_factors=2, rank=4)
    opt = torch.optim.SGD(adapter.cores.parameters(), lr=0.1)
    x = torch.randn(5, 16)

    opt.zero_grad()
    adapter(x).pow(2).sum().backward()
    assert adapter.cores[-1].grad is not None and torch.any(adapter.cores[-1].grad != 0)
    assert torch.all(adapter.cores[0].grad == 0)  # expected at step 0, matches LoRA's B=0 init
    for p in adapter.base.parameters():
        assert p.grad is None  # base stays frozen
    opt.step()

    opt.zero_grad()
    adapter(x).pow(2).sum().backward()
    for core in adapter.cores:
        assert core.grad is not None
        assert torch.any(core.grad != 0)  # by step 2, every core is receiving signal


def test_gradient_descent_over_tt_cores_learns_a_target_function():
    # The actual empirical claim this module exists to support: training the
    # cores directly (not compressing a pre-existing matrix into TT form)
    # should be able to fit an arbitrary target correction via SGD, unlike
    # post-hoc TT-SVD compression of a fixed low-rank matrix (which does NOT
    # work well — see shared/tensor_compress.py's real-scale test findings).
    torch.manual_seed(4)
    d_out, d_in, target_rank = 32, 32, 4
    u = torch.randn(d_out, target_rank) * 0.1
    v = torch.randn(target_rank, d_in) * 0.1
    target = u @ v  # an arbitrary low-rank target the adapter never sees directly

    row_shape = balanced_factors(d_out, 2)
    col_shape = balanced_factors(d_in, 2)
    cores = init_tt_cores(row_shape, col_shape, rank=6)
    # override zero-init for this test: we WANT signal from step 0 to measure
    # convergence, the no-op property is already covered by the test above.
    with torch.no_grad():
        cores[-1].copy_(torch.randn_like(cores[-1]) * 0.05)
    params = list(cores)
    opt = torch.optim.Adam(params, lr=0.05)

    x = torch.randn(64, d_in)
    y_target = x @ target.T

    losses = []
    for _ in range(300):
        opt.zero_grad()
        y_pred = tt_forward(x, params)
        loss = (y_pred - y_target).pow(2).mean()
        loss.backward()
        opt.step()
        losses.append(loss.item())

    # Observed empirically: ~10x reduction (0.0406 -> 0.0039) over 300 steps.
    # Assert a comfortable, still-meaningful margin rather than pin the exact
    # number, so this stays a real convergence check without being brittle.
    assert losses[-1] < losses[0] * 0.2, (
        f"TT-cores did not converge: loss {losses[0]:.4f} -> {losses[-1]:.4f}"
    )
