import torch
import torch.nn as nn

from .utils import generate_src_mask, generate_tgt_mask
from .embedding import EmbeddingLayer
from .layers import (
    AddNormLayer,
    MultiHeadAttentionSubLayer,
    FFNSubLayer,
    ClassifierHead
)

class EncoderBlock(nn.Module):
    def __init__(self, d_model=512, heads=8, d_ff=2048, p_drop=0.1):
        super().__init__()
        self.attn_layer = AddNormLayer(MultiHeadAttentionSubLayer(d_model=d_model, h=heads),d_model, p_drop)
        self.ffn_layer = AddNormLayer(FFNSubLayer(d_model=d_model, d_ff=d_ff),d_model, p_drop)
        
    def forward(self, x, mask=None):
        return self.ffn_layer(self.attn_layer(x, mask= mask)) 
    
class DecoderBlock(nn.Module):
    def __init__(self, d_model=512, heads=8, d_ff=2048,p_drop=0.1):
        super().__init__()
        self.masked_attn_layer = AddNormLayer(MultiHeadAttentionSubLayer(d_model, heads), d_model, p_drop)
        self.cross_attn_layer = AddNormLayer(MultiHeadAttentionSubLayer(d_model, heads), d_model, p_drop)
        self.ffn_layer = AddNormLayer(FFNSubLayer(d_model=d_model, d_ff=d_ff), d_model, p_drop)
        
    def forward(self, x, encoder_out, src_mask=None, tgt_mask=None):
        x = self.masked_attn_layer(x, mask=tgt_mask)
        x = self.cross_attn_layer(x, key_value=encoder_out,mask=src_mask)
        out = self.ffn_layer(x)
        return out
    
class Transformer(nn.Module):
    def __init__(self, num_layers=6, d_model=512, heads=8, d_ff=2048, p_drop=0.1,
                src_vocab_size = 400, tgt_vocab_size = 400, share_embeddings=True):
        super().__init__()
        
        self.num_layers = num_layers
        self.share_embeddings = share_embeddings and (src_vocab_size == tgt_vocab_size)
        
        self.input_emb = EmbeddingLayer(d_model=d_model, vocab_size=src_vocab_size, p_drop=p_drop)
        self.output_emb = EmbeddingLayer(d_model=d_model, vocab_size=tgt_vocab_size, p_drop=p_drop)
        
        self.encoder_blocks = nn.ModuleList([
            EncoderBlock(d_model=d_model, heads=heads, d_ff=d_ff, p_drop=p_drop)
            for i in range(self.num_layers)
        ])
        
        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(d_model=d_model, heads=heads, d_ff=d_ff, p_drop=p_drop) 
            for i in range(self.num_layers)
        ])
        
        self.final_head = ClassifierHead(d_model, tgt_vocab_size)
        
        if self.share_embeddings:
            self.output_emb.token_emb.embedding.weight = self.input_emb.token_emb.embedding.weight
            self.final_head.linear.weight = self.input_emb.token_emb.embedding.weight
        
    def encode(self, src, src_mask=None):
        x = self.input_emb(src)
        for enc in self.encoder_blocks:
            x = enc(x, src_mask)
        return x
    
    def decode(self, enc_out, tgt, src_mask = None, tgt_mask=None):
        x = self.output_emb(tgt)
        for dec in self.decoder_blocks:
            x = dec(x, enc_out, src_mask, tgt_mask)
        
        return self.final_head(x)
    
    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        
        memory = self.encode(src, src_mask)
        logits = self.decode(memory, tgt, src_mask, tgt_mask)
        return logits
    
    @torch.no_grad
    def generate(self, src, bos_idx, eos_idx, max_len=64):
        self.eval()
        
        src_mask = generate_src_mask(src)
        
        memory = self.encode(src, src_mask)
        
        generated = torch.full((src.size(0), 1), bos_idx, dtype=torch.long, device=src.device)
        
        for _ in range(max_len):
            tgt_mask = generate_tgt_mask(generated)
            logits = self.decode(memory, generated, src_mask, tgt_mask)
            
            next_token = logits[:, -1].argmax(dim=-1, keepdim=True)
            
            generated = torch.cat([generated, next_token], dim=1)
            
            if (next_token == eos_idx).all():
                break
        return generated