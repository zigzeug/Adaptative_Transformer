import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class TransformerEmbeddings(nn.Module):
    def __init__(self, vocab_size, d_model, max_len=512):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, d_model)
        self.position_embeddings = PositionalEncoding(d_model, max_len)
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self, input_ids):
        embeddings = self.word_embeddings(input_ids)
        embeddings = self.position_embeddings(embeddings)
        embeddings = self.layer_norm(embeddings)
        return self.dropout(embeddings)

# ===============================
# Baseline Transformer Classifier
# ===============================
class BaselineTransformerClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes=3, d_model=256, num_heads=8, num_layers=3, max_len=512):
        super().__init__()
        self.embeddings = TransformerEmbeddings(vocab_size, d_model, max_len)
        
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=num_heads, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids, attention_mask=None, ratio_override=None):
        x = self.embeddings(input_ids)
        
        if attention_mask is not None:
            # PyTorch expects True for padding tokens to ignore
            pad_mask = (attention_mask == 0)
        else:
            pad_mask = None
            
        x = self.encoder(x, src_key_padding_mask=pad_mask)
        
        if attention_mask is not None:
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(x.size()).float()
            sum_embeddings = torch.sum(x * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            pooled = sum_embeddings / sum_mask
        else:
            pooled = x.mean(dim=1)
            
        logits = self.classifier(pooled)
        return logits, [], []


# ===============================
# Adaptive Multi-Head Attention (Contribution)
# ===============================
class AdaptiveMultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads, alpha=0.001):
        super().__init__()
        assert d_model % num_heads == 0

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.alpha = alpha

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.budget_net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1)
        )
        self.expert_net = nn.Linear(d_model, num_heads)
        self.last_selected = None

    def forward(self, x, attention_mask=None, ratio_override=None):
        B, N, D = x.shape

        if attention_mask is not None:
            expanded_mask = attention_mask.unsqueeze(-1).expand(x.size()).float()
            pooled = (x * expanded_mask).sum(dim=1) / torch.clamp(expanded_mask.sum(dim=1), min=1e-9)
        else:
            pooled = x.mean(dim=1)

        s = torch.sigmoid(self.budget_net(pooled)).squeeze(-1)

        if ratio_override is not None:
            s = torch.ones_like(s) * ratio_override

        k = torch.clamp((s * self.num_heads).long(), min=1)

        logits = self.expert_net(pooled)
        p = F.softmax(logits, dim=-1)

        topk_vals, topk_idx = torch.topk(p, k.max().item(), dim=-1)

        self.last_selected = topk_idx[0, :k[0]].tolist()

        mask = torch.arange(self.num_heads, device=x.device).unsqueeze(0) == topk_idx.unsqueeze(-1)
        mask = mask.any(dim=1)

        qkv = self.qkv(x)
        qkv = qkv.view(B, N, 3, self.num_heads, self.d_head)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k_, v = qkv[0], qkv[1], qkv[2]

        selected_q = q[mask].view(B, -1, N, self.d_head)
        selected_k = k_[mask].view(B, -1, N, self.d_head)
        selected_v = v[mask].view(B, -1, N, self.d_head)

        scores = torch.matmul(selected_q, selected_k.transpose(-2, -1)) / math.sqrt(self.d_head)
        
        if attention_mask is not None:
            extended_attention_mask = (1.0 - attention_mask[:, None, None, :]) * -10000.0
            scores = scores + extended_attention_mask

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, selected_v)

        full_out = torch.zeros(B, self.num_heads, N, self.d_head, device=x.device)
        full_out[mask] = out.view(-1, N, self.d_head)

        full_out = full_out.permute(0, 2, 1, 3).contiguous()
        full_out = full_out.view(B, N, self.d_model)
        out = self.out_proj(full_out)

        # Retourne (output, s_tensor, p_tensor) au lieu de (output, reg_loss_scalar, s_scalar)
        return out, s, p

# ===============================
# Adaptive Transformer Block
# ===============================
class AdaptiveTransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, alpha=0.001):
        super().__init__()
        self.attn = AdaptiveMultiHeadAttention(d_model, num_heads, alpha)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, 4*d_model),
            nn.ReLU(),
            nn.Linear(4*d_model, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, attention_mask=None, ratio_override=None):
        attn_out, s, p = self.attn(x, attention_mask, ratio_override)
        x = self.norm1(x + attn_out)
        ff_out = self.ff(x)
        x = self.norm2(x + ff_out)
        return x, s, p

# ===============================
# Adaptive Transformer Classifier
# ===============================
class AdaptiveTransformerClassifier(nn.Module):
    def __init__(self, vocab_size, num_classes=3, d_model=256, num_heads=8, num_blocks=3, alpha=0.001, max_len=512):
        super().__init__()
        self.embeddings = TransformerEmbeddings(vocab_size, d_model, max_len)
        self.blocks = nn.ModuleList([
            AdaptiveTransformerBlock(d_model, num_heads, alpha) for _ in range(num_blocks)
        ])
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, input_ids, attention_mask=None, ratio_override=None):
        x = self.embeddings(input_ids)
        all_s = []
        all_p = []

        for block in self.blocks:
            x, s, p = block(x, attention_mask, ratio_override)
            all_s.append(s)
            all_p.append(p)
        
        if attention_mask is not None:
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(x.size()).float()
            sum_embeddings = torch.sum(x * input_mask_expanded, 1)
            sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
            pooled = sum_embeddings / sum_mask
        else:
            pooled = x.mean(dim=1)
            
        logits = self.classifier(pooled)
        return logits, all_s, all_p
