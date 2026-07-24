"""TT-LoRA: a LoRA-style adapter whose correction term is parameterized DIRECTLY
as trainable Tensor-Train (Matrix-Product-Operator) cores, trained by gradient
descent from initialization — NOT derived by compressing an already-trained
LoRA matrix after the fact.

Why the distinction matters (see shared/tensor_compress.py's docstring for the
TT/quantum-many-body background): an arbitrary rank-R matrix does not, in
general, have a compatible low TT-rank once reshaped into a tensor network
under a generic axis factorization — verified empirically (a rank-32
5120x5120 LoRA delta needed TT-rank far beyond 2048, with >40% relative
error, to approximate via post-hoc TT-SVD). But gradient descent over the
TT-cores' OWN parameter space does not have that problem: it searches
directly for cores whose contraction fits the target, unconstrained by any
pre-existing factorization. This module implements that directly-trained
path; shared/tests/test_tt_lora.py checks empirically that it actually
learns, not just that it is shaped correctly.

Literature: Novikov et al., "Tensorizing Neural Networks" (2015); Yang et al.,
"LoRETTA: Low-Rank Economic Tensor-Train Adaptation" (NAACL 2024) is the
closest precedent for applying this specifically to LoRA-style adapters.
"""
from __future__ import annotations

import torch
from torch import nn

from shared.tensor_compress import balanced_factors


def tt_forward(x: torch.Tensor, cores: list[torch.Tensor]) -> torch.Tensor:
    """Apply a chain of TT/MPO cores to `x`'s last dimension.

    `cores[i]` has shape ``(r_i, m_i, n_i, r_{i+1})`` with ``r_0 = r_d = 1``
    (row-factor m_i, col-factor n_i, TT bond ranks r). `x`'s last dim must
    equal ``prod(n_i)``; the output's last dim is ``prod(m_i)``. All leading
    dims of `x` are treated as batch dims and preserved.
    """
    col_shape = tuple(core.shape[2] for core in cores)
    batch_shape = x.shape[:-1]
    batch_numel = x.numel() // x.shape[-1] if x.numel() else 1

    state = x.reshape(batch_numel, 1, *col_shape)  # (B, r_0=1, n_1, ..., n_d)
    produced = 0
    for core in cores:
        core = core.to(x.dtype)
        bond_axis = 1 + produced
        col_axis = bond_axis + 1
        # Contract this core's (r_prev, n_i) against state's (bond, n_i) axes.
        # tensordot appends the core's UNcontracted axes (m_i, r_next) at the
        # end of the result; move them back to sit right after produced_m,
        # restoring the (B, *produced_m, bond, *remaining_n) invariant.
        state = torch.tensordot(state, core, dims=([bond_axis, col_axis], [0, 2]))
        state = state.movedim(-2, bond_axis)
        state = state.movedim(-1, bond_axis + 1)
        produced += 1

    state = state.squeeze(-1)  # drop the final trivial bond r_d = 1
    return state.reshape(*batch_shape, -1)


def init_tt_cores(
    row_shape: tuple[int, ...],
    col_shape: tuple[int, ...],
    rank: int,
    device=None,
    dtype: torch.dtype = torch.float32,
) -> nn.ParameterList:
    """Random-init TT-cores with the LAST core zeroed, so the adapter starts as
    an exact no-op (matching LoRA's B=0 convention) while still letting every
    core receive gradient from step 1 (zeroing only the last core, not all of
    them, avoids the all-zero-everywhere dead-gradient trap some naive
    zero-inits fall into)."""
    d = len(row_shape)
    ranks = [1] + [rank] * (d - 1) + [1]
    cores = []
    for i in range(d):
        r0, r1 = ranks[i], ranks[i + 1]
        scale = 1.0 / max(1, (r0 * row_shape[i] * col_shape[i]) ** 0.5)
        core = torch.randn(r0, row_shape[i], col_shape[i], r1, device=device, dtype=dtype) * scale
        if i == d - 1:
            core = torch.zeros_like(core)
        cores.append(nn.Parameter(core))
    return nn.ParameterList(cores)


class TTLinear(nn.Module):
    """Drop-in adapter module: ``y = base(x) + scaling * tt_forward(x, cores)``.

    `base` is a frozen ``nn.Linear`` (or any callable with the same
    signature); only the TT-cores are trainable. Not wired into PEFT/Unsloth's
    tuner machinery yet — this is the standalone, independently-testable
    building block for that integration.
    """

    def __init__(self, base: nn.Module, in_features: int, out_features: int,
                 num_factors: int = 2, rank: int = 8, scaling: float = 1.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.row_shape = balanced_factors(out_features, num_factors)
        self.col_shape = balanced_factors(in_features, num_factors)
        self.scaling = scaling
        example_param = next(self.base.parameters(), None)
        dtype = example_param.dtype if example_param is not None else torch.float32
        device = example_param.device if example_param is not None else None
        self.cores = init_tt_cores(self.row_shape, self.col_shape, rank, device=device, dtype=dtype)

    def num_trainable_params(self) -> int:
        return sum(c.numel() for c in self.cores)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scaling * tt_forward(x, list(self.cores))
