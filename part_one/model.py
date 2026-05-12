import math
import torch
import torch.nn as nn
import config


class ALPE(nn.Module):
    def __init__(self, T, d):
        super().__init__()
        pe = torch.zeros(T, d)
        pos = torch.arange(T, dtype=torch.float).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d, 2, dtype=torch.float) * (-math.log(10000.0) / d)
        )
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:d//2])
        self.register_buffer("pe", pe)

        self.conv    = nn.Conv1d(d, d, kernel_size=3, padding=1, bias=False)
        self.eca_avg = nn.AdaptiveAvgPool1d(1)
        self.eca_conv = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, mask):
        B = x.shape[0]
        pe = self.pe.unsqueeze(0).expand(B, -1, -1).clone()
        if mask is not None:
            pe = pe * (1.0 - mask.unsqueeze(-1))
        pe = pe.transpose(1, 2)                        
        pe = self.conv(pe)                             
        y  = self.eca_avg(pe).transpose(1, 2)         
        w  = self.sigmoid(self.eca_conv(y)).transpose(1, 2)  
        pe = pe * w
        return pe.transpose(1, 2)                      


class CNNSubModule(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=3):
        super().__init__()
        p = kernel_size // 2
        self.conv1 = nn.Conv1d(in_c, out_c, kernel_size, padding=p, bias=False)
        self.bn1   = nn.BatchNorm1d(out_c)
        self.conv2 = nn.Conv1d(out_c, out_c, kernel_size, padding=p, bias=False)
        self.bn2   = nn.BatchNorm1d(out_c)
        self.skip  = nn.Conv1d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()
        self.relu  = nn.ReLU(inplace=True)

    def forward(self, x):
        xt  = x.transpose(1, 2)
        out = self.bn2(self.conv2(self.relu(self.bn1(self.conv1(xt)))))
        out = self.relu(out + self.skip(xt))
        return out.transpose(1, 2)


class TransformerSubModule(nn.Module):
    def __init__(self, d_model, n_head, T, use_alpe=False):
        super().__init__()
        self.use_alpe = use_alpe
        if use_alpe:
            self.alpe = ALPE(T=T, d=d_model)

        self.attn  = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_head,
            batch_first=True, dropout=0.0
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        if self.use_alpe and mask is not None:
            x = x + self.alpe(x, mask)
        attn_out, _ = self.attn(x, x, x)
        x = self.norm1(x + attn_out)
        x = self.norm2(x + self.ff(x))
        return x


class CTFusion(nn.Module):
    def __init__(self, in_c, out_c, n_head, kernel_size, T, use_alpe=False):
        super().__init__()
        half = out_c // 2
        self.cnn = CNNSubModule(in_c, half, kernel_size)
        self.transformer = TransformerSubModule(in_c, n_head, T, use_alpe)
        self.proj = nn.Linear(in_c, half)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x, mask=None):
        cnn_out = self.cnn(x)
        trans_out = self.transformer(x, mask)
        trans_out = self.proj(trans_out)
        fused = torch.cat([cnn_out, trans_out], dim=-1)
        pooled = self.pool(fused.transpose(1, 2))
        return pooled.transpose(1, 2)


class MCTNet(nn.Module):
    def __init__(self, n_classes, region_key="arkansas"):
        super().__init__()
        cfg         = config.REGIONS[region_key]
        n_stage     = cfg["n_stage"]
        n_head      = cfg["n_head"]
        kernel_size = cfg["kernel_size"]
        T           = config.N_TIMESTEPS
        d0          = 20
        d           = d0

        self.proj = nn.Linear(config.N_BANDS, d0)

        self.stages = nn.ModuleList()
        for i in range(n_stage):
            out_c = d * 2
            self.stages.append(
                CTFusion(
                    in_c        = d,
                    out_c       = out_c,
                    n_head      = n_head,
                    kernel_size = kernel_size,
                    T           = T,
                    use_alpe    = (i == 0),
                )
            )
            d = out_c
            T //= 2

        self.classifier = nn.Linear(d, n_classes)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm1d, nn.LayerNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x, mask=None):
        x = self.proj(x)
        for i, stage in enumerate(self.stages):
            m = mask if i == 0 else None
            x = stage(x, m)
        x = x.max(dim=1).values
        return self.classifier(x)

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)