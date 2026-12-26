import torch
import math
import torch.nn as nn
import torch.nn.functional as F

class Embedding(nn.Module):
    def __init__(self, vocab_size, max_seq_ln, embed_dim):
        super().__init__()
        
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.position_embed = nn.Embedding(max_seq_ln, embed_dim)

    def forward(self, id_x):

        seq_ln = id_x.shape[1]
        position = torch.arange(0, seq_ln, device=id_x.device)

        return self.token_embed(id_x) + self.position_embed(position)

class CausalSelfAttention(nn.Module):
    def __init__(self, n_heads, embed_dim, max_seq_ln, dropout=0.1):
        super().__init__()
        assert embed_dim % n_heads == 0

        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads

        self.q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v = nn.Linear(embed_dim, embed_dim, bias=False)

        self.output = nn.Linear(embed_dim, embed_dim)
        self.output.RESIDUAL_SCALE = True

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        attn_mask = torch.tril(torch.ones(max_seq_ln, max_seq_ln))
        self.register_buffer("attn_mask", attn_mask.view(1, 1, max_seq_ln, max_seq_ln))

    def forward(self, x):
        batch, seq_ln, embed_dim = x.shape

        q = self.q(x).view(batch, seq_ln, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(batch, seq_ln, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(batch, seq_ln, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(self.attn_mask[:, :, :seq_ln,: seq_ln] == 0, float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        output = attn_weights @ v
        output = output.transpose(1, 2).contiguous().view(batch, seq_ln, embed_dim)

        return self.resid_dropout(self.output(output))

class FeedForward(nn.Module):
    def __init__(self, embed_dim, ffn_dim, dropout=0.1):
        super().__init__()

        ffn_dim = ffn_dim or 4 * embed_dim

        self.w1 = nn.Linear(embed_dim, ffn_dim, bias=False)
        self.at_fn = nn.GELU()
        self.w2 = nn.Linear(ffn_dim, embed_dim, bias=False)
        self.w2.RESIDUAL_SCALE = True
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        x = self.w1(x)
        x = self.at_fn(x)
        x = self.w2(x)
        x = self.dropout(x)

        return x

class TransformerBlock(nn.Module):
    def __init__(self, n_heads, embed_dim, ffn_dim, max_seq_ln, dropout=0.1):
        super().__init__()

        self.l1 = nn.LayerNorm(embed_dim)
        self.attn = CausalSelfAttention(n_heads, embed_dim, max_seq_ln, dropout)
        self.l2 = nn.LayerNorm(embed_dim)
        self.ffn = FeedForward(embed_dim, ffn_dim, dropout)

    def forward(self,x):

        x = x + self.attn(self.l1(x))
        x = x + self.ffn(self.l2(x))

        return x

class GPT_Transformer(nn.Module):
    def __init__(self, vocab_size, n_heads, embed_dim, ffn_dim, max_seq_ln, n_layers,dropout=0.1):
        super().__init__()
        self.n_layers = n_layers

        self.embed = Embedding(vocab_size, max_seq_ln, embed_dim)
        self.dropout = nn.Dropout(dropout)

        self.blocks = nn.ModuleList([
            TransformerBlock(n_heads, embed_dim, ffn_dim, max_seq_ln, dropout) 
            for _ in range(n_layers)
        ])

        self.l_final = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)

        self.apply(self._init_weights)
        self.lm_head.weight = self.embed.token_embed.weight

    def _init_weights(self, module):

        if isinstance(module, nn.Linear):
            std = 0.02
            if getattr(module, "RESIDUAL_SCALE", False):
                std *= (2 * self.n_layers) ** -0.5
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def config_optimizers(self, weight_decay, lr, betas=(0.9, 0.95)):
        decay_params = [p for p in self.parameters() if p.requires_grad and p.dim() >= 2]
        nondecay_params = [p for p in self.parameters() if p.requires_grad and p.dim() < 2]

        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nondecay_params, "weight_decay": 0.0}
        ]

        return torch.optim.AdamW(optim_groups, lr=lr, betas=betas)

    def forward(self, id_x):

        x = self.dropout(self.embed(id_x))
        for block in self.blocks:
            x = block(x)

        x = self.l_final(x)
        logits = self.lm_head(x)

        return logits