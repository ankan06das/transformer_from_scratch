import torch
import torch.nn as nn
import math

def attention(Q, K, V, mask = None,return_attention=False):
    # Q : (B, head, Lq, d_k)
    # K : (B, head, Lk, d_k)
    # V : (B, head, Lk, d_v)
    
    d_k = Q.size(-1)
    scores = Q@K.transpose(-2, -1)/math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = torch.softmax(scores, dim=-1)
    if return_attention:
        return weights @ V, weights
    return weights @ V # (B, head, Lq, d_v)


class MultiHeadAttentionSubLayer(nn.Module):
    def __init__(self, d_model=512, h=8):
        super().__init__()
        
        assert d_model % h == 0
        
        self.heads = h
        self.d_model = d_model
        self.d = d_model // self.heads
        
        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wkv = nn.Linear(d_model, 2 * d_model, bias=False)
        
        self.Wo = nn.Linear(d_model, d_model, bias=False)
        
    def forward(self, query, key_value=None, mask=None):
        if key_value is None:
            key_value = query
            
        B, L_q, _ = query.shape
        _, L_k, _ = key_value.shape
        
        Q = self.Wq(query).view(B, L_q, self.heads, self.d).transpose(1,2)
        K, V = self.Wkv(key_value).chunk(2, dim=-1)
        K = K.view(B, L_k, self.heads, self.d).transpose(1,2)
        V = V.view(B, L_k, self.heads, self.d).transpose(1,2)
        
        O, attn = attention(Q, K, V, mask, return_attention=True)
        self.last_attn = attn.detach()# (B, H, L, d)
        O = O.transpose(1,2).reshape(B, L_q, -1)
        
        return self.Wo(O)

class FFNSubLayer(nn.Module):
    def __init__(self, d_model=512, d_ff=2048):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model)
        )
    def forward(self, x):
        return self.ffn(x)


class AddNormLayer(nn.Module):
    def __init__(self, SubLayer, d_model=64, p_drop=0.1):
        super().__init__()
        self.sublayer = SubLayer
        self.layernorm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p_drop)

    def forward(self,x, *args, **kwargs):
        return x + self.dropout(self.sublayer(self.layernorm(x), *args, **kwargs))
    
class ClassifierHead(nn.Module):
    def __init__(self,d_model=512, tgt_vocab_size=2000):
        super().__init__()
        self.linear = nn.Linear(d_model, tgt_vocab_size)
        # Not applying this cause pytorch already applies softmax internally in CELoss 
        # self.softmax = nn.Softmax(dim=-1) 
    def forward(self, x):
        # x should be (B, L_q, d_model) and output should be (B, L_q, vocab_size) which is the probs
        return self.linear(x)