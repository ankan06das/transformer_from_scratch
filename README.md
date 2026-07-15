# Transformer from Scratch

A minimal, educational implementation of the Transformer architecture (Vaswani et al., 2017) in PyTorch. Includes a complete French→English translation demo notebook.

## Features

- **Clean implementation**: ~200 lines of core transformer code (no external dependencies beyond PyTorch)
- **Full encoder-decoder**: Multi-head attention, FFN, residual connections, layer norm
- **Sinusoidal positional embeddings**: No learned position embeddings needed
- **Weight sharing**: Input/output embeddings + output projection share weights (when vocab sizes match)
- **Causal masking**: Proper autoregressive decoding with triangular attention masks
- **Greedy decoding**: Autoregressive generation with `generate()` method

## Installation

```bash
git clone https://github.com/yourusername/transformer-from-scratch.git
cd transformer-from-scratch
pip install -r requirements.txt
```

## Quick Start

```python
import torch
from transformer import Transformer

model = Transformer(
    num_layers=6,
    d_model=512,
    heads=8,
    d_ff=2048,
    src_vocab_size=30000,
    tgt_vocab_size=30000,
)

src = torch.randint(0, 30000, (2, 10))  # (batch, seq_len)
tgt = torch.randint(0, 30000, (2, 8))
logits = model(src, tgt)  # (batch, tgt_len, vocab_size)
```

## Architecture

```
src (B, L_src) ──► Embed + PosEnc ──► Encoder × N ──► memory (B, L_src, d_model)
                                                                  │
tgt (B, L_tgt) ──► Embed + PosEnc ──► Decoder × N ◄───────────────┘
                              │
                              ▼
                         ClassifierHead ──► logits (B, L_tgt, vocab)
```

## Demo: French→English Translation

Run the interactive notebook:

```bash
jupyter notebook french_translation_demo.ipynb
```

The notebook demonstrates:
- French tokenization (handles contractions: *l', d', qu'*)
- Parallel data preparation & batching
- Training with teacher forcing
- Attention visualization (encoder self-attn, decoder self-attn, cross-attn)
- Greedy decoding on held-out sentences
- Model checkpointing

**Note**: The included toy dataset (40 sentence pairs) is intentionally tiny to run quickly. The model will overfit - this demonstrates the need for real parallel corpora (WMT, Multi30k, Opus) and subword tokenization (BPE/SentencePiece) for practical translation.

## Project Structure

```
transformer_from_scratch/
├── transformer/
│   ├── __init__.py          # Package exports
│   ├── model.py             # Transformer, EncoderBlock, DecoderBlock
│   ├── layers.py            # Attention, FFN, AddNorm, ClassifierHead
│   ├── embedding.py         # TokenEmbedding, PositionalEncoding, EmbeddingLayer
│   └── utils.py             # Mask generation, special token constants
├── french_translation_demo.ipynb  # Complete translation demo
├── requirements.txt
└── README.md
```

## Extending for Real Tasks

For production use, consider adding:
- **Subword tokenization** (SentencePiece, HuggingFace tokenizers)
- **Label smoothing** in CrossEntropyLoss
- **Learning rate schedule**: Warmup + inverse sqrt decay
- **Beam search** decoding
- **Mixed precision** training (AMP)
- **Distributed training** (DDP)
- **Metrics**: BLEU, chrF, COMET

## License

MIT License - feel free to use for learning or production.