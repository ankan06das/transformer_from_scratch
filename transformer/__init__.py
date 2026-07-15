"""
Transformer from Scratch - A minimal PyTorch implementation of the Transformer architecture.

This package provides:
- Multi-head attention with causal masking
- Encoder-decoder architecture
- Sinusoidal positional embeddings
- Weight sharing between embeddings and output projection
- Greedy decoding for seq2seq tasks
"""

from .model import Transformer
from .layers import (
    MultiHeadAttentionSubLayer,
    FFNSubLayer,
    AddNormLayer,
    ClassifierHead,
    attention,
)
from .embedding import (
    TokenEmbedding,
    SinusoidalPositionalEncoding,
    EmbeddingLayer,
)
from .utils import (
    PAD,
    BOS,
    EOS,
    generate_src_mask,
    generate_tgt_mask,
)

__version__ = "0.1.0"
__all__ = [
    "Transformer",
    "MultiHeadAttentionSubLayer",
    "FFNSubLayer",
    "AddNormLayer",
    "ClassifierHead",
    "attention",
    "TokenEmbedding",
    "SinusoidalPositionalEncoding",
    "EmbeddingLayer",
    "PAD",
    "BOS",
    "EOS",
    "generate_src_mask",
    "generate_tgt_mask",
]