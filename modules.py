import torch
import torch.nn as nn
import torch.nn.functional as F


def autopad(k, p=None):
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class Conv(nn.Module):
    def __init__(self, c_in, c_out, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, s, autopad(k, p), groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ContextAttentionBlock(nn.Module):

    def __init__(self, c_in, c_out=None, reduction=16):
        super().__init__()
        c_out = c_out or c_in
        c_mid = max(c_in // reduction, 8)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_fc = nn.Sequential(
            nn.Conv2d(c_in, c_mid, 1, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_mid, c_in, 1, bias=False),
            nn.Sigmoid(),
        )

        self.local_attn = nn.Sequential(
            nn.Conv2d(c_in, c_in, kernel_size=3, padding=1, groups=c_in, bias=False),
            nn.BatchNorm2d(c_in),
            nn.SiLU(inplace=True),
            nn.Conv2d(c_in, c_in, kernel_size=1, bias=False),
            nn.Sigmoid(),
        )

        self.residual = Conv(c_in, c_in, k=1, act=False)

        self.fuse = Conv(c_in * 3, c_out, k=1)

    def forward(self, x):
        g = x * self.global_fc(self.global_pool(x))   
        l = x * self.local_attn(x)                    
        r = self.residual(x)                          
        y = torch.cat([g, l, r], dim=1)
        return self.fuse(y)

class SKAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        c_mid = max(channels // reduction, 8)

        self.branch_3 = Conv(channels, channels, k=3)
        self.branch_5 = Conv(channels, channels, k=5)

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, c_mid, 1, bias=False)
        self.bn = nn.BatchNorm2d(c_mid)
        self.act = nn.SiLU(inplace=True)

        self.fc2 = nn.Conv2d(c_mid, channels * 2, 1, bias=False)

    def forward(self, x):
        u1 = self.branch_3(x)
        u2 = self.branch_5(x)
        u = u1 + u2

        s = self.pool(u)
        z = self.act(self.bn(self.fc1(s)))
        ab = self.fc2(z)                                 
        b, _, _, _ = ab.shape
        ab = ab.view(b, 2, -1, 1, 1)
        ab = F.softmax(ab, dim=1)                        

        a = ab[:, 0]
        b_ = ab[:, 1]
        return u1 * a + u2 * b_

class CAB_SK_Block(nn.Module):
    def __init__(self, c_in, c_out=None):
        super().__init__()
        c_out = c_out or c_in
        self.cab = ContextAttentionBlock(c_in, c_out)
        self.sk = SKAttention(c_out)

    def forward(self, x):
        return self.sk(self.cab(x))


if __name__ == "__main__":
    for c in [64, 128, 256]:
        x = torch.randn(2, c, 32, 32)

        cab = ContextAttentionBlock(c)
        sk = SKAttention(c)
        combo = CAB_SK_Block(c)

        y1 = cab(x)
        y2 = sk(x)
        y3 = combo(x)

        n_cab = sum(p.numel() for p in cab.parameters())
        n_sk = sum(p.numel() for p in sk.parameters())
        n_combo = sum(p.numel() for p in combo.parameters())

        print(f"channels={c:4d} | "
              f"CAB out={tuple(y1.shape)} params={n_cab:,} | "
              f"SK  out={tuple(y2.shape)} params={n_sk:,} | "
              f"Combo out={tuple(y3.shape)} params={n_combo:,}")

    print("\nAll modules forward-pass successfully.")
