"""A small bidirectional Transformer. No masks, padding or task-specific layers."""
import math
import torch
from torch import nn
from torch.nn import functional as F

VOCAB, LENGTH, WIDTH = 16, 8, 48
VARIANTS = ('base','no_pos','relative','relative1','h1','h2','h8','no_skip','no_norm','no_mlp','linear_mlp')
FOLLOWUP = ('no_attn_skip','no_ffn_skip')


class Block(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.heads = int(variant[1:]) if variant.startswith('h') else 4
        self.attn_skip = variant not in ('no_skip','no_attn_skip')
        self.ffn_skip = variant not in ('no_skip','no_ffn_skip')
        self.norm1 = nn.LayerNorm(WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3*WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.mlp = nn.Sequential(nn.Linear(WIDTH, 2*WIDTH), nn.GELU(),
                                 nn.Linear(2*WIDTH, WIDTH))
        self.bias = nn.Parameter(torch.zeros(self.heads, 2*LENGTH-1)) if variant.startswith('relative') else None
        self.scale = 1.0 if variant == 'relative1' else 5.0
        # Instantiate first to keep common random weights paired between variants.
        if variant == 'no_norm':
            self.norm1 = self.norm2 = nn.Identity()
        if variant == 'no_mlp':
            self.norm2 = self.mlp = None
        if variant == 'linear_mlp':
            self.mlp[1] = nn.Identity()

    def forward(self, x, offsets, mute=None):
        b, t, d = x.shape
        h = self.heads
        q, k, v = self.qkv(self.norm1(x)).view(b,t,3,h,d//h).permute(2,0,3,1,4).unbind()
        score = (q @ k.transpose(-2,-1)) / math.sqrt(d//h)
        if self.bias is not None:
            score = score + self.scale * self.bias[:,offsets]
        attn = score.softmax(-1)
        z = attn @ v
        if mute is not None:
            z = z.clone()
            z[:,mute] = 0
        z = self.out(z.transpose(1,2).reshape(b,t,d))
        x = x + z if self.attn_skip else z
        if self.mlp is not None:
            z = self.mlp(self.norm2(x))
            x = x + z if self.ffn_skip else z
        return x, attn


class Transformer(nn.Module):
    def __init__(self, variant='base'):
        super().__init__()
        assert variant in VARIANTS + FOLLOWUP
        self.variant = variant
        self.emb = nn.ModuleList(nn.Embedding(n,d) for n,d in
                                 [(VOCAB,12),(VOCAB,16),(VOCAB,12),(2,8)])
        self.pos = nn.Parameter(torch.randn(LENGTH, WIDTH)*0.6)
        if variant in ('no_pos','relative','relative1'):
            self.pos = None
        self.blocks = nn.ModuleList(Block(variant) for _ in range(2))
        self.final = nn.Identity() if variant == 'no_norm' else nn.LayerNorm(WIDTH)
        self.readout = nn.Linear(WIDTH,VOCAB)

    def forward(self, tokens, *, trace=False, mute=None):
        t = tokens.shape[1]
        x = torch.cat([layer(tokens[:,:,i]) for i,layer in enumerate(self.emb)], -1)
        offsets = None
        if self.pos is not None:
            p = self.pos
            if t != LENGTH:
                # Explicit inference-only rule. Never read untrained position vectors.
                p = F.interpolate(p.T[None], size=t, mode='linear', align_corners=True)[0].T
            x = x + p
        elif self.variant.startswith('relative'):
            i = torch.arange(t, device=x.device)
            offsets = (i[None,:] - i[:,None]).clamp(1-LENGTH,LENGTH-1) + LENGTH-1
        attention, states = [], []
        for layer,block in enumerate(self.blocks):
            head = mute[1] if mute is not None and mute[0] == layer else None
            x, a = block(x, offsets, head)
            if trace:
                attention.append(a)
                states.append(x)
        logits = self.readout(self.final(x))
        return (logits, attention, states) if trace else logits
