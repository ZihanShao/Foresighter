"""Attention permissions shared by dense references, Triton, and decoding.

Permissions depend only on metadata, roots and the local window. Preparing a
layout adds a backend mask without mutating its permissions. Prepared layouts
are reused across layers/passes and outside checkpoints. No per-root KV copies.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel

from .state import SequenceMetadata

if TYPE_CHECKING:
    from torch.nn.attention.flex_attention import BlockMask

AttentionKind = Literal["real", "pseudo", "refiner", "latent_refiner"]
AttentionBackend = Literal["sdpa", "sdpa_auto", "triton"]
MaskFunction = Callable[[Tensor, Tensor, Tensor, Tensor], Tensor]

# R1 retains the exact prefix + root-local 2x2 permissions. Bound the shared
# boolean mask (B=8,T=2048 needs 192 MiB), and require fused CUDA attention so
# dispatch cannot silently materialize the much larger B*H*Q*K score tensor.
R1_MAX_MASK_BYTES = 256 * 1024 * 1024


@dataclass(frozen=True)
class AttentionLayout:
    """Queries map to physical real slots through roots[Q], never through RoPE.

    Real/refiner keys occupy [0, T); pseudo layouts append own-branch keys [T,T+Q).
    mask is either bool [B, 1, Q, key_length], a BlockMask, or not yet prepared.
    With split_pseudo, the prepared mask covers only the real-prefix keys.
    Freezing fields prevents a cached mask becoming stale after a role/window edit.
    """

    metadata: SequenceMetadata
    roots: Tensor
    kind: AttentionKind
    window: int | None = None
    backend: AttentionBackend = "sdpa"
    mask: Tensor | BlockMask | None = field(default=None, repr=False, compare=False)

    block_first_to_second: bool = False
    # Execution-only factorization: mask describes the real prefix; the
    # root-local pseudo key is merged using its exact softmax normalizer.
    split_pseudo: bool = False

    def __post_init__(self) -> None:
        if self.kind not in ("real", "pseudo", "refiner", "latent_refiner"):
            raise ValueError(f"Unknown attention kind {self.kind!r}; use real, pseudo, refiner or latent_refiner")
        if self.backend not in ("sdpa", "sdpa_auto", "triton"):
            raise ValueError(f"Unknown attention backend {self.backend!r}")
        if self.window is not None and (type(self.window) is not int or self.window < 0):
            raise ValueError("attention window must be a nonnegative integer or None")
        if self.roots.ndim != 1 or self.roots.numel() == 0 or self.roots.dtype != torch.long:
            raise ValueError("attention roots must be a nonempty 1D int64 tensor of real slots")
        if self.kind == "latent_refiner" and (
            self.roots.numel() % 2 or not torch.equal(self.roots[::2], self.roots[1::2])
        ):
            raise ValueError("latent_refiner roots must be adjacent identical pairs")
        if self.roots.device != self.metadata.valid.device:
            raise ValueError("attention roots and metadata must be on the same device")

    @property
    def query_length(self) -> int:
        return self.roots.numel()

    @property
    def key_length(self) -> int:
        return self.metadata.length + (self.query_length if self.kind in ("pseudo", "latent_refiner") else 0)

    def mask_mod(self) -> MaskFunction:
        # A plain four-argument function is required by FlexAttention. Capture only
        # metadata, not the layout/BlockMask, to avoid a reference cycle.
        meta, roots, kind, window = self.metadata, self.roots, self.kind, self.window
        query_length, key_length = self.query_length, self.key_length
        block_first_to_second = self.block_first_to_second

        def permitted(b, h, q, kv):
            # FlexAttention evaluates masks on padded tiles as well as logical rows.
            root = roots[q.clamp(max=query_length - 1)]
            key = kv.clamp(max=meta.length - 1)
            valid_query = meta.valid[b, root]
            real = (kv < meta.length) & (kv <= root) & meta.valid[b, key]
            real = real & meta.documents[b, root].eq(meta.documents[b, key])
            if window is not None:
                distance = meta.ranks[b, root] + (kind == "pseudo") - meta.ranks[b, key]
                real = real & (distance <= window)
            own = (kv == meta.length + q) if kind == "pseudo" else False
            if kind == "latent_refiner":
                # Flattened [root0.slot0, root0.slot1, root1.slot0, ...].
                # Both slots read through the ORIGINAL root, regardless of RoPE.
                local = kv - meta.length
                own = (kv >= meta.length) & ((local // 2) == (q // 2))
                if block_first_to_second:
                    own = own & ~((q % 2 == 0) & (local % 2 == 1))
            return (q < query_length) & (kv < key_length) & valid_query & (real | own)

        return permitted

    def dense_mask(self) -> Tensor:
        """Materialize permissions for small debug cases; costs O(B * Q * key_length)."""
        device = self.metadata.valid.device
        b = torch.arange(self.metadata.valid.shape[0], device=device)[:, None, None]
        q = torch.arange(self.query_length, device=device)[None, :, None]
        kv = torch.arange(self.key_length, device=device)[None, None, :]
        return self.mask_mod()(b, 0, q, kv)[:, None]

    def prepare(self) -> AttentionLayout:
        """Return a prepared copy; callers must keep the returned layout."""
        if self.mask is not None:
            return self
        device = self.metadata.valid.device
        batch = self.metadata.valid.shape[0]
        if self.kind == "latent_refiner" and device.type != "cpu":
            if device.type != "cuda" or self.backend not in {"sdpa_auto", "triton"}:
                raise RuntimeError("R1 accelerator execution requires CUDA sdpa_auto or triton")
            # Triton uses a sparse BlockMask, never the dense B*Q*K mask.
            mask_bytes = batch * self.query_length * self.key_length
            if self.backend == "sdpa_auto" and mask_bytes > R1_MAX_MASK_BYTES:
                raise RuntimeError(
                    f"R1 exact mask needs {mask_bytes} bytes; bounded CUDA limit is "
                    f"{R1_MAX_MASK_BYTES}. Reduce microbatch or sequence length."
                )
        if self.backend == "triton":
            if device.type != "cuda":
                raise RuntimeError(
                    "Triton attention requires CUDA; select attention_backend: sdpa "
                    "explicitly for the dense reference"
                )
            from torch.nn.attention.flex_attention import FlexKernelOptions, create_block_mask

            if "BACKEND" not in FlexKernelOptions.__annotations__:
                raise RuntimeError("This PyTorch lacks explicit FlexAttention BACKEND selection")
            mask = create_block_mask(
                self.mask_mod(),
                batch,
                None,
                self.query_length,
                self.key_length,
                device=device,
                _compile=True,
            )
        else:
            mask = self.dense_mask()
        return replace(self, mask=mask)


@dataclass(frozen=True)
class AttentionPlan:
    """One batch/query set, one backend policy, privately memoized prepared layouts.

    With roots=None, every real slot gets one query (parallel training). Decoding
    supplies one explicit root. Tensors are borrowed and must not be edited in place.
    """

    metadata: SequenceMetadata
    pseudo_backend: AttentionBackend
    roots: Tensor | None = None
    _layouts: dict[tuple[AttentionKind, int | None, bool], AttentionLayout] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _batch_plans: dict[int, "AttentionPlan"] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if self.pseudo_backend not in ("sdpa", "sdpa_auto", "triton"):
            raise ValueError(f"Unknown pseudo attention backend {self.pseudo_backend!r}")
        if self.roots is None:
            object.__setattr__(
                self,
                "roots",
                torch.arange(self.metadata.length, device=self.metadata.valid.device),
            )

    def get(self, kind: AttentionKind, window: int | None = None, *,
            block_first_to_second: bool = False) -> AttentionLayout:
        backend = self.pseudo_backend if kind == "pseudo" else "sdpa_auto"
        # Explicit dense reference also fixes the real/refiner backend to math.
        if self.pseudo_backend == "sdpa":
            backend = "sdpa"
        key = kind, window, block_first_to_second
        if key not in self._layouts:
            self._layouts[key] = AttentionLayout(
                self.metadata,
                self.roots.repeat_interleave(2) if kind == "latent_refiner" else self.roots,
                kind, window, backend, block_first_to_second=block_first_to_second,
            ).prepare()
        return self._layouts[key]

    def repeat_batch(self, repeats: int) -> AttentionPlan:
        """Reuse candidate layouts across outer passes, preserving plan subclasses."""
        if repeats not in self._batch_plans:
            self._batch_plans[repeats] = self._repeat_batch(repeats)
        return self._batch_plans[repeats]

    def _repeat_batch(self, repeats: int) -> AttentionPlan:
        return replace(self, metadata=self.metadata.repeat_batch(repeats))


@lru_cache(maxsize=1)
def _compiled_flex():
    from torch.nn.attention.flex_attention import flex_attention

    return torch.compile(flex_attention, fullgraph=True)


def _split_pseudo_attention(query, key, value, layout):
    """Prefix attention plus one own key, with a differentiable LSE merge.

    Avoid the sparse diagonal tiles over the appended pseudo-key bank. The
    prefix log normalizer MUST remain differentiable to preserve Q/K gradients.
    BF16 reductions can round differently from the single attention kernel.
    """
    if layout.kind != "pseudo" or query.shape[1] != key.shape[1]:
        raise ValueError("split pseudo attention requires pseudo layout and equal Q/KV heads")
    length = layout.metadata.length
    real_key, real_value = key[:, :, :length], value[:, :, :length]
    if layout.backend == "triton":
        from torch.nn.attention.flex_attention import AuxRequest

        prefix, aux = _compiled_flex()(
            query, real_key, real_value, block_mask=layout.mask,
            kernel_options={"BACKEND": "TRITON"}, return_aux=AuxRequest(lse=True),
        )
        lse = aux.lse
    else:
        # Small CPU reference, including empty/padded rows without NaN gradients.
        with sdpa_kernel(SDPBackend.MATH):
            prefix = F.scaled_dot_product_attention(query, real_key, real_value,
                                                   attn_mask=layout.mask)
        dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
        scores = (query.to(dtype) @ real_key.to(dtype).transpose(-1, -2)) * query.shape[-1] ** -0.5
        scores = scores.masked_fill(~layout.mask, float("-inf"))
        scores = torch.where(layout.mask.any(-1, keepdim=True), scores, 0)
        lse = scores.logsumexp(-1)
    dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    own_score = (query.to(dtype) * key[:, :, length:].to(dtype)).sum(-1) * query.shape[-1] ** -0.5
    own_weight = torch.sigmoid(own_score - lse).unsqueeze(-1)
    mixed = prefix.to(dtype) * (1 - own_weight) + value[:, :, length:].to(dtype) * own_weight
    valid = layout.metadata.valid[:, layout.roots][:, None, :, None]
    return torch.where(valid, mixed, 0).to(query.dtype)


def attend(
    query: Tensor, key: Tensor, value: Tensor, layout: AttentionLayout, dropout: float = 0.0
) -> Tensor:
    """Q [B,Hq,Q,D], K/V [B,Hkv,S,D]; validate geometry before kernel dispatch."""
    if layout.mask is None:
        raise RuntimeError("Prepare attention layouts outside checkpointed operators")
    if (
        query.ndim != 4
        or key.ndim != 4
        or value.shape != key.shape
        or query.shape[0] != key.shape[0]
        or query.shape[-1] != key.shape[-1]
        or query.shape[0] != layout.metadata.valid.shape[0]
        or query.shape[2] != layout.query_length
        or key.shape[2] != layout.key_length
    ):
        raise ValueError(
            f"{layout.kind} attention expects Q=[B,Hq,{layout.query_length},D] and "
            f"K/V=[B,Hkv,{layout.key_length},D]; got Q={tuple(query.shape)}, "
            f"K={tuple(key.shape)}, V={tuple(value.shape)}"
        )
    if key.shape[1] < 1 or query.shape[1] % key.shape[1]:
        raise ValueError(f"{layout.kind} attention requires Hq to be a multiple of Hkv")
    if layout.split_pseudo:
        if dropout:
            raise ValueError("split pseudo attention requires attention_dropout=0")
        return _split_pseudo_attention(query, key, value, layout)
    if layout.backend == "triton":
        if dropout:
            raise ValueError(
                "The Triton pseudo path requires attention_dropout=0; "
                "select the dense reference to test dropout"
            )
        return _compiled_flex()(
            query,
            key,
            value,
            block_mask=layout.mask,
            enable_gqa=query.shape[1] != key.shape[1],
            # R2's expanded-context permissions need more mask temporaries.
            # The default 128x128 tile spills heavily on H800 (255 registers,
            # 6.7 KiB stack/thread). Smaller forward tiles retain the identical
            # softmax/mask computation without that register pressure.
            kernel_options=(
                {"BACKEND": "TRITON", "fwd_BLOCK_M": 32, "fwd_BLOCK_N": 64}
                if layout.kind == "expanded_latent" else {"BACKEND": "TRITON"}
            ),
        )
    kwargs = {
        "attn_mask": layout.mask,
        "dropout_p": dropout,
        "enable_gqa": query.shape[1] != key.shape[1],
    }
    if layout.backend == "sdpa":
        with sdpa_kernel(SDPBackend.MATH):
            return F.scaled_dot_product_attention(query, key, value, **kwargs)
    if layout.kind == "latent_refiner" and query.device.type == "cuda":
        # Efficient SDPA does not accept enable_gqa on all supported versions.
        # Repeat KV heads only (linear storage), never per-root prefix copies.
        if query.shape[1] != key.shape[1]:
            groups = query.shape[1] // key.shape[1]
            key = key.repeat_interleave(groups, dim=1)
            value = value.repeat_interleave(groups, dim=1)
            kwargs["enable_gqa"] = False
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION,
                         SDPBackend.CUDNN_ATTENTION]):
            return F.scaled_dot_product_attention(query, key, value, **kwargs)
    return F.scaled_dot_product_attention(query, key, value, **kwargs)
