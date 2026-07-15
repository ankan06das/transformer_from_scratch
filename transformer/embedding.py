import math
import torch.nn as nn
import torch

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size:int, d_model: int):
        super().__init__()

        self.d_model = d_model
        self.embedding = nn.Embedding(vocab_size, d_model)

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len)
        Returns:
            (batch, seq_len, d_model)
        """
        return self.embedding(x) * math.sqrt(self.d_model)
    

class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len:int=5000, p_drop=0.1):
        super().__init__()

        pe = torch.zeros(max_len, d_model)
        positions = torch.arange(max_len).unsqueeze(1)

        div_term = torch.exp(torch.arange(0, d_model, 2)* (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(positions * div_term)
        pe[:, 1::2] = torch.cos(positions * div_term)

        pe = pe.unsqueeze(0)

        self.dropout = nn.Dropout(p_drop)
        self.register_buffer("pe", pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Adds positional encodings to the input embeddings and applies dropout.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model).

        Returns:
            Tensor of the same shape with positional encodings added and dropout applied.
        """
        out = x + self.pe[:, :x.size(1)]
        return self.dropout(out)
    
class EmbeddingLayer(nn.Module):
    def __init__(self, d_model=512, vocab_size=5000, max_len=5000, p_drop=0.1):
        super().__init__()
        self.token_emb = TokenEmbedding(vocab_size, d_model)
        self.pos_emb = SinusoidalPositionalEncoding(d_model, max_len, p_drop)
    
    def forward(self, x):
        """
        Args:
            x: (B, L)
        Returns:
            Tensor of shape (B, L, d_model)
        """
        return self.pos_emb(self.token_emb(x))
        
        