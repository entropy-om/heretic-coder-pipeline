"""Quantum-inspired tensor-network (Tensor-Train / Matrix-Product-Operator)
compression of a LoRA weight delta.

This is a CLASSICAL algorithm — no quantum hardware involved anywhere. The
"quantum-inspired" label is precise, not marketing: Tensor-Train decomposition
(Oseledets, 2011) is the same mathematical formalism physicists use to
represent large quantum many-body wavefunctions compactly as a Matrix Product
State (White, DMRG, 1992) — a chain of small "core" tensors linked by a bounded
"bond dimension" (here called TT-rank). Applying it to neural network weight
tensors was proposed by Novikov et al., "Tensorizing Neural Networks" (2015),
and to LoRA specifically by e.g. LoRETTA (Yang et al., 2024).

A LoRA delta ``B @ A`` (shape ``out_dim x in_dim``) is reshaped into a
higher-order tensor by factoring each dimension, then decomposed into a chain
of TT-cores via sequential SVD truncation (TT-SVD). Reconstructing from the
cores approximates the original delta; the approximation error and the
resulting parameter count are both measured, not assumed — see
``compress_lora_delta``'s returned stats.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


def balanced_factors(n: int, num_factors: int = 2) -> tuple[int, ...]:
    """Split `n` into `num_factors` roughly-equal integer factors whose product
    is exactly `n`. Prefers small primes so a LoRA dimension like 5120 becomes
    e.g. (64, 80) rather than a lopsided (1, 5120) that would defeat TT-SVD."""
    if num_factors < 1:
        raise ValueError("num_factors must be >= 1")
    if num_factors == 1:
        return (n,)
    best = None
    target = round(n ** (1 / num_factors))
    # Search divisors of n near the target root, recursing on the remainder.
    for a in range(target, 0, -1):
        if n % a == 0:
            rest = balanced_factors(n // a, num_factors - 1)
            candidate = (a, *rest)
            if best is None or _spread(candidate) < _spread(best):
                best = candidate
    if best is None:
        best = (n,) + (1,) * (num_factors - 1)
    return best


def _spread(factors: tuple[int, ...]) -> int:
    return max(factors) - min(factors)


def _tt_svd(tensor: torch.Tensor, max_rank: int | None, eps: float | None) -> list[torch.Tensor]:
    """Core TT-SVD (Oseledets 2011): sequential unfold -> truncated SVD -> reshape.
    Returns a list of 3D cores ``(r_{k-1}, dim_k, r_k)`` with ``r_0 = r_d = 1``.
    Truncation is by `max_rank` (cap) and/or `eps` (drop singular values whose
    cumulative relative Frobenius contribution is below `eps`), whichever is
    stricter — matching the paper's error-bounded variant when `eps` is set."""
    dims = list(tensor.shape)
    d = len(dims)
    cores: list[torch.Tensor] = []
    remainder = tensor.reshape(dims[0], -1).to(torch.float32)
    r_prev = 1
    for k in range(d - 1):
        rows = r_prev * dims[k]
        remainder = remainder.reshape(rows, -1)
        u, s, vh = torch.linalg.svd(remainder, full_matrices=False)
        rank = _truncation_rank(s, max_rank, eps)
        u, s, vh = u[:, :rank], s[:rank], vh[:rank, :]
        cores.append(u.reshape(r_prev, dims[k], rank))
        remainder = torch.diag(s) @ vh
        r_prev = rank
    cores.append(remainder.reshape(r_prev, dims[-1], 1))
    return cores


def _truncation_rank(singular_values: torch.Tensor, max_rank: int | None, eps: float | None) -> int:
    n = singular_values.numel()
    rank = n if max_rank is None else min(max_rank, n)
    if eps is not None and n > 0:
        total = float((singular_values ** 2).sum())
        if total > 0:
            cum = torch.cumsum(singular_values ** 2, dim=0)
            kept = int((cum / total < 1 - eps).sum().item()) + 1
            rank = min(rank, max(1, kept))
    return max(1, rank)


def _tt_reconstruct(cores: list[torch.Tensor]) -> torch.Tensor:
    result = cores[0]
    for core in cores[1:]:
        # (..., r_k) x (r_k, dim, r_{k+1}) -> (..., dim, r_{k+1})
        result = torch.tensordot(result, core, dims=([-1], [0]))
    return result.squeeze(0).squeeze(-1)


@dataclass(slots=True)
class TTCompressionResult:
    cores: list[torch.Tensor]
    row_shape: tuple[int, ...]
    col_shape: tuple[int, ...]
    original_shape: tuple[int, int]
    original_params: int
    tt_params: int
    relative_frobenius_error: float

    @property
    def compression_ratio(self) -> float:
        """>1 means the TT form is smaller than the dense delta it replaces."""
        return self.original_params / self.tt_params if self.tt_params else float("inf")

    def reconstruct(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        # _tt_reconstruct gives back the MERGED-axis tensor, shape
        # (m1*n1, m2*n2, ..., md*nd) — each axis still bundles one (row, col)
        # factor pair. Split every merged axis back into (m_i, n_i) first...
        tensor = _tt_reconstruct(self.cores)
        d = len(self.row_shape)
        split_shape: list[int] = []
        for m, n in zip(self.row_shape, self.col_shape):
            split_shape.extend([m, n])
        tensor = tensor.reshape(*split_shape)  # (m1,n1,m2,n2,...,md,nd)
        # ...then un-interleave to (m1,...,md,n1,...,nd), the exact inverse of
        # compress_lora_delta's forward permutation, before flattening to a matrix.
        perm = list(range(0, 2 * d, 2)) + list(range(1, 2 * d, 2))
        tensor = tensor.permute(*perm).contiguous()
        return tensor.reshape(*self.original_shape).to(dtype)


def compress_lora_delta(
    delta: torch.Tensor,
    num_factors: int = 2,
    max_rank: int | None = None,
    eps: float | None = 1e-2,
) -> TTCompressionResult:
    """Decompose a LoRA weight delta (``out_dim x in_dim``) into TT-cores.

    `eps` (default 1%) bounds the relative Frobenius reconstruction error —
    the compression is allowed to use whatever rank is needed to hit that
    bound, up to `max_rank` if given. Both the achieved compression ratio and
    the ACTUAL measured error are returned; neither is assumed.
    """
    if delta.ndim != 2:
        raise ValueError(f"expected a 2D weight delta, got shape {tuple(delta.shape)}")
    out_dim, in_dim = delta.shape
    row_shape = balanced_factors(out_dim, num_factors)
    col_shape = balanced_factors(in_dim, num_factors)

    # Interleave row/col factors (m1,n1,m2,n2,...) so each TT-core naturally
    # carries one row-factor and one col-factor -> a Matrix Product Operator.
    interleaved_shape: list[int] = []
    for m, n in zip(row_shape, col_shape):
        interleaved_shape.extend([m, n])
    tensor = delta.reshape(*row_shape, *col_shape)
    d = len(row_shape)
    perm = []
    for i in range(d):
        perm.extend([i, d + i])
    tensor = tensor.permute(*perm).contiguous().reshape(*interleaved_shape)

    # Merge each (row_factor, col_factor) pair into one axis so TT-SVD sees a
    # plain d-way tensor; each resulting core is stored with that same merged
    # middle axis (reconstruct() splits it back out — see there for the inverse).
    merged_dims = [m * n for m, n in zip(row_shape, col_shape)]
    merged_tensor = tensor.reshape(*merged_dims)
    cores = _tt_svd(merged_tensor, max_rank, eps)

    original_params = out_dim * in_dim
    tt_params = sum(c.numel() for c in cores)

    result = TTCompressionResult(
        cores=cores,
        row_shape=row_shape,
        col_shape=col_shape,
        original_shape=(out_dim, in_dim),
        original_params=original_params,
        tt_params=tt_params,
        relative_frobenius_error=0.0,
    )
    approx = result.reconstruct(dtype=delta.dtype)
    denom = torch.linalg.norm(delta.to(torch.float32))
    err = 0.0 if float(denom) == 0.0 else float(
        torch.linalg.norm((approx - delta).to(torch.float32)) / denom
    )
    result.relative_frobenius_error = err
    return result
