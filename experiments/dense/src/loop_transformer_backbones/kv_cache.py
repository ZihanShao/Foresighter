"""Explicit inference-only append cursors for compatible backbone KV storage."""
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass
class AppendKV:
    key: Tensor
    value: Tensor
    length: int

    @classmethod
    def from_prefix(cls, pair, capacity):
        key, value = pair
        if torch.is_grad_enabled():
            raise RuntimeError("Preallocated KV storage is inference-only")
        if key.ndim != 4 or value.shape != key.shape or capacity < key.shape[2]:
            raise ValueError("Invalid KV prefix or storage capacity")
        shape = (*key.shape[:2], capacity, key.shape[-1])
        result = cls(key.new_empty(shape), value.new_empty(shape), key.shape[2])
        result.key[:, :, :result.length].copy_(key)
        result.value[:, :, :result.length].copy_(value)
        return result

    def append(self, key, value):
        if torch.is_grad_enabled():
            raise RuntimeError("Preallocated KV append is inference-only")
        if (key.ndim != 4 or value.shape != key.shape or key.shape[:2] != self.key.shape[:2]
                or key.shape[-1] != self.key.shape[-1]
                or key.dtype != self.key.dtype or value.dtype != self.value.dtype
                or key.device != self.key.device or value.device != self.value.device):
            raise ValueError("New KV tensors do not match preallocated storage")
        end = self.length + key.shape[2]
        if end > self.key.shape[2]:
            raise ValueError("Preallocated KV capacity exceeded")
        self.key[:, :, self.length:end].copy_(key)
        self.value[:, :, self.length:end].copy_(value)
        self.length = end
        return self.key[:, :, :end], self.value[:, :, :end]

    def scratch_branch(self):
        # A pseudo token writes the reserved slot after the real prefix. Its
        # cursor is temporary and never advances the persistent real cursor.
        return AppendKV(self.key, self.value, self.length)

    def fork(self):
        return self.from_prefix((self.key[:, :, :self.length], self.value[:, :, :self.length]),
                                self.key.shape[2])
