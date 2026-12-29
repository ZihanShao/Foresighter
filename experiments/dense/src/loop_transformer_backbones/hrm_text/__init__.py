"""Shared causal HRM-Text operators for controlled architecture comparisons.

Source equations: sapientinc/HRM-Text at
aaa948ea674fd84b7bc455c9cfb455ecfefdf914, models/{layers,transformer,common}.py.
This is a portable implementation, not a copy of its FlashAttention kernels.
"""

from .block import HRMBackbone, HRMBlock, HRMRMSNorm

__all__ = ["HRMBackbone", "HRMBlock", "HRMRMSNorm"]
