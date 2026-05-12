import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional

class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.drop_prob == 0.0:
            return x
        keep = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask  = torch.bernoulli(torch.full(shape, keep, device=x.device))
        return x * mask / keep

class SpectralSE(nn.Module):
    def __init__(self, n_bands: int, reduction: int = 2):
        super().__init__()
        hidden = max(n_bands // reduction, 1)
        self.fc = nn.Sequential(
            nn.Linear(n_bands, hidden, bias=False),
            nn.ReLU(),
            nn.Linear(hidden, n_bands, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: Tensor) -> Tensor:
        w = x.mean(dim=1)           
        w = self.fc(w).unsqueeze(1) 
        return x * w

class ALPE(nn.Module):
    def __init__(self, d_model: int, max_len: int = 36):
        super().__init__()
        pe  = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(
            torch.arange(0, d_model, 2).float()
            * (-np.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:d_model // 2])
        self.register_buffer('pe', pe)

        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        B, T, C = x.shape
        pe    = self.pe[:T].unsqueeze(0).expand(B, -1, -1)
        valid = (1.0 - mask).unsqueeze(-1)
        pe    = pe * valid
        pe_t  = self.conv(pe.permute(0, 2, 1)).permute(0, 2, 1)
        return self.norm(x + pe_t)

class FiLMLayer(nn.Module):
    def __init__(self, d_model: int, n_cov_feat: int):
        super().__init__()
        self.gen_scale = nn.Linear(n_cov_feat, d_model)
        self.gen_shift = nn.Linear(n_cov_feat, d_model)

    def forward(self, x: Tensor, cov_feat: Tensor) -> Tensor:
        scale = self.gen_scale(cov_feat).unsqueeze(1)  
        shift = self.gen_shift(cov_feat).unsqueeze(1)
        return x * (1 + scale) + shift

class PyramidBranch(nn.Module):
    def __init__(self, d_model: int, n_head: int, dilation: int,
                 drop_path: float = 0.1):
        super().__init__()
        pad = dilation
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3,
                      dilation=dilation, padding=pad),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(d_model, n_head,
                                           batch_first=True, dropout=0.1)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model),
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: Tensor) -> Tensor:
        c = self.conv(x.permute(0, 2, 1)).permute(0, 2, 1)
        c = c[:, :x.shape[1], :]   
        t = self.norm1(x + c)
        t_a, _ = self.attn(t, t, t)
        t = t + self.drop_path(t_a)
        t = t + self.drop_path(self.ffn(self.norm2(t)))
        return t


class CrossScaleAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, n_scales: int = 3):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head,
                                          batch_first=True, dropout=0.05)
        self.proj = nn.Linear(d_model * n_scales, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, scales: list[Tensor]) -> Tensor:
        cat   = torch.cat(scales, dim=-1)        
        fused = self.proj(cat)                   
        fused_a, _ = self.attn(fused, fused, fused)
        return self.norm(fused + fused_a)


class DAPSF(nn.Module):
    def __init__(self, d_model: int, n_head: int,
                 drop_path: float = 0.1):
        super().__init__()
        self.fine   = PyramidBranch(d_model, n_head, dilation=1,
                                    drop_path=drop_path)
        self.medium = PyramidBranch(d_model, n_head, dilation=2,
                                    drop_path=drop_path)
        self.coarse = PyramidBranch(d_model, n_head, dilation=4,
                                    drop_path=drop_path)
        self.cross  = CrossScaleAttention(d_model, n_head, n_scales=3)
        self.pool   = nn.MaxPool1d(kernel_size=2)
        self.norm   = nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        f = self.fine(x)
        m = self.medium(x)
        c = self.coarse(x)
        fused = self.cross([f, m, c])           
        fused = self.norm(fused)
        out   = self.pool(fused.permute(0, 2, 1)).permute(0, 2, 1)
        return out


class LTAE(nn.Module):
    def __init__(self, d_model: int, n_head: int = 4):
        super().__init__()
        assert d_model % n_head == 0, "d_model doit être divisible par n_head"
        self.n_head  = n_head
        self.d_head  = d_model // n_head
        self.d_model = d_model
        self.master_query = nn.Parameter(torch.randn(1, 1, d_model))

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out    = nn.Linear(d_model, d_model)
        self.norm   = nn.LayerNorm(d_model)

    def forward(self, x: Tensor) -> Tensor:
        B, T, C = x.shape
        q = self.q_proj(self.master_query.expand(B, -1, -1)) 
        k = self.k_proj(x)                                    
        v = self.v_proj(x)

        def _split(t, seq):
            return t.view(B, seq, self.n_head, self.d_head).transpose(1, 2)

        q = _split(q, 1)
        k = _split(k, T)
        v = _split(v, T)

        scale   = self.d_head ** -0.5
        scores  = torch.einsum('bnqd,bnkd->bnqk', q, k) * scale
        weights = F.softmax(scores, dim=-1)                    
        ctx     = torch.einsum('bnqk,bnkd->bnqd', weights, v) 
        ctx     = ctx.transpose(1, 2).reshape(B, 1, C)       
        out     = self.out(ctx).squeeze(1)                     

        return self.norm(out)



class CovariateHyperNet(nn.Module):

    def __init__(self, n_cov: int, hidden: int = 64,
                 out_feat: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_cov, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, out_feat),
        )
        self.out_feat = out_feat

    def forward(self, cov: Tensor) -> Tensor:
        return self.net(cov)   


class HyperTempNet(nn.Module):

    def __init__(self,
                 n_classes : int,
                 n_bands   : int = 10,
                 n_stages  : int = 3,
                 n_head    : int = 4,
                 d_model   : int = 16,
                 n_cov     : int = 0,
                 drop_path : float = 0.1):
        super().__init__()
        self.n_cov   = n_cov
        self.d_model = d_model

        self.spectral_se  = SpectralSE(n_bands)
        self.input_proj   = nn.Sequential(
            nn.Linear(n_bands, d_model),
            nn.LayerNorm(d_model),
        )
        self.alpe = ALPE(d_model)

        cov_feat_dim = 0
        if n_cov > 0:
            self.hyper_net = CovariateHyperNet(n_cov,
                                                hidden=64,
                                                out_feat=32)
            cov_feat_dim   = 32
            self.film_layers = nn.ModuleList(
                [FiLMLayer(d_model, cov_feat_dim)
                 for _ in range(n_stages + 1)]
            )
        else:
            self.hyper_net   = None
            self.film_layers = None

        dp_rates = [drop_path * i / max(n_stages - 1, 1)
                    for i in range(n_stages)]
        self.stages = nn.ModuleList([
            DAPSF(d_model, n_head, drop_path=dp_rates[i])
            for i in range(n_stages)
        ])

        ltae_heads = min(n_head, d_model)
        while d_model % ltae_heads != 0:
            ltae_heads -= 1
        self.ltae = LTAE(d_model, n_head=ltae_heads)

        class_in = d_model + cov_feat_dim
        self.classifier = nn.Sequential(
            nn.Linear(class_in, class_in * 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(class_in * 2, n_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: Tensor, mask: Tensor,
                cov: Optional[Tensor] = None) -> Tensor:
        x = self.spectral_se(x)           
        x = self.input_proj(x)            

        x = self.alpe(x, mask)

        cov_feat = None
        if self.n_cov > 0 and cov is not None and self.hyper_net is not None:
            cov_feat = self.hyper_net(cov)         

            x = self.film_layers[0](x, cov_feat)

        for i, stage in enumerate(self.stages):
            x = stage(x)
            if cov_feat is not None and self.film_layers is not None:
                x = self.film_layers[i + 1](x, cov_feat)

        feat = self.ltae(x)              

        if cov_feat is not None:
            feat = torch.cat([feat, cov_feat], dim=1)  

        return self.classifier(feat)      

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, n_classes: int, smoothing: float = 0.1,
                 weight: Optional[Tensor] = None):
        super().__init__()
        self.smoothing = smoothing
        self.n_classes = n_classes
        self.weight    = weight

    def forward(self, pred: Tensor, target: Tensor) -> Tensor:
        log_p = F.log_softmax(pred, dim=-1)

        with torch.no_grad():
            smooth_val = self.smoothing / (self.n_classes - 1)
            soft = torch.full_like(log_p, smooth_val)
            soft.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)

        loss = -(soft * log_p)
        if self.weight is not None:
            w = self.weight[target].unsqueeze(1)
            loss = loss * w

        return loss.sum(dim=-1).mean()
