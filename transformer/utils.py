import torch
PAD = 0
BOS = 1
EOS = 2

def generate_src_mask(src, pad_idx=PAD):
    return (src != pad_idx).unsqueeze(1).unsqueeze(2)

def generate_tgt_mask(tgt, pad_idx=PAD, bos_idx=BOS):
    B, L = tgt.shape
    
    padding_mask = (tgt != pad_idx).unsqueeze(1).unsqueeze(2)
    causal_mask = torch.tril(torch.ones(L, L, device=tgt.device, dtype=torch.bool)).unsqueeze(0).unsqueeze(0)
    
    return padding_mask & causal_mask