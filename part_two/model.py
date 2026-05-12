import numpy as np
import torch
import torch.nn as nn

class ECA(nn.Module):
 
    def __init__(self, channels: int, kernel_size: int = 3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.conv     = nn.Conv1d(1, 1, kernel_size=kernel_size,
                                  padding=kernel_size // 2, bias=False)
        self.sigmoid  = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.avg_pool(x).transpose(1, 2)    
        w = self.sigmoid(self.conv(w)).transpose(1, 2)  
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
        pe[:, 1::2] = torch.cos(pos * div[: d_model // 2])
        self.register_buffer('pe', pe)          

        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.eca  = ECA(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
     
        B, T, C = x.shape
        pe = self.pe[:T].unsqueeze(0).expand(B, -1, -1)   

        valid = (1.0 - mask).unsqueeze(-1)                 
        pe    = pe * valid

        pe_t  = pe.permute(0, 2, 1)                       
        pe_t  = self.eca(self.conv(pe_t))
        return x + pe_t.permute(0, 2, 1)


class CTFusion(nn.Module):

    def __init__(self, d_model: int, n_head: int, kernel_size: int = 3):
        super().__init__()
        pad = kernel_size // 2

        self.norm1 = nn.LayerNorm(d_model)
        self.attn  = nn.MultiheadAttention(d_model, n_head, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn   = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Linear(d_model * 2, d_model),
        )

        self.cnn = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size, padding=pad),
            nn.BatchNorm1d(d_model),
            nn.ReLU(),
            nn.Conv1d(d_model, d_model, kernel_size, padding=pad),
            nn.BatchNorm1d(d_model),
        )
        self.relu = nn.ReLU()

        self.proj = nn.Conv1d(d_model * 2, d_model, kernel_size=1)
        self.pool = nn.MaxPool1d(kernel_size=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
      
        t = self.norm1(x)
        t, _ = self.attn(t, t, t)
        t = self.norm2(x + t)
        t = t + self.ffn(t)                          

        c = x.permute(0, 2, 1)
        c = self.relu(self.cnn(c) + c)               

        t_c   = t.permute(0, 2, 1)                   
        fused = self.proj(torch.cat([t_c, c], dim=1))
        fused = self.pool(fused)                     

        return fused.permute(0, 2, 1)               


class MCTNet(nn.Module):

    def __init__(self, n_classes: int, n_bands: int = 10,
                 n_stages: int = 3, n_head: int = 5,
                 d_model: int = 10, n_cov: int = 0):
        super().__init__()
        self.n_cov = n_cov

        self.alpe   = ALPE(d_model)
        self.stages = nn.ModuleList(
            [CTFusion(d_model, n_head) for _ in range(n_stages)]
        )
        self.global_pool = nn.AdaptiveMaxPool1d(1)

        if n_cov > 0:
            self.cov_branch = nn.Sequential(
                nn.Linear(n_cov, 32),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(32, 16),
                nn.ReLU(),
            )
            self.classifier = nn.Linear(d_model + 16, n_classes)
        else:
            self.cov_branch = None
            self.classifier = nn.Linear(d_model, n_classes)

    def forward(self, x: torch.Tensor, mask: torch.Tensor,
                cov: torch.Tensor = None) -> torch.Tensor:
        x = self.alpe(x, mask)
        for stage in self.stages:
            x = stage(x)

        feat = self.global_pool(
            x.permute(0, 2, 1)
        ).squeeze(-1)

        if self.n_cov > 0 and cov is not None and self.cov_branch is not None:
            cov_feat = self.cov_branch(cov)            
            feat = torch.cat([feat, cov_feat], dim=1)  

        return self.classifier(feat)                  
