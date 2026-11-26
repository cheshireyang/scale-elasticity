"""Small CIFAR architectures: CNN (pre-activation ResNet), ViT, MLP-Mixer, and a
diagonal state-space model (S4D-style) over the patch sequence."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


class Normalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


# ---------------------------------------------------------------- CNN
class PreActBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.short = None
        if stride != 1 or cin != cout:
            self.short = nn.Conv2d(cin, cout, 1, stride, bias=False)

    def forward(self, x):
        o = F.relu(self.bn1(x))
        sc = self.short(o) if self.short is not None else x
        o = self.conv1(o)
        o = self.conv2(F.relu(self.bn2(o)))
        return o + sc


class ResNet(nn.Module):
    def __init__(self, width=32, blocks=(2, 2, 2, 2), n_classes=10):
        super().__init__()
        self.stem = nn.Conv2d(3, width, 3, 1, 1, bias=False)
        layers, cin = [], width
        for i, nb in enumerate(blocks):
            cout = width * 2 ** i
            for j in range(nb):
                layers.append(PreActBlock(cin, cout, 2 if (j == 0 and i > 0) else 1))
                cin = cout
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(cin)
        self.head = nn.Linear(cin, n_classes)

    def forward(self, x):
        o = self.layers(self.stem(x))
        o = F.relu(self.bn(o)).mean(dim=(2, 3))
        return self.head(o)


class WideBasicBlock(nn.Module):
    """Standard WideResNet block (Zagoruyko & Komodakis 2016; Hendrycks et al. 2020 AugMix)."""

    def __init__(self, in_planes, out_planes, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, out_planes, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.conv2 = nn.Conv2d(out_planes, out_planes, 3, 1, 1, bias=False)
        self.equalInOut = (in_planes == out_planes)
        self.convShortcut = (not self.equalInOut) and nn.Conv2d(in_planes, out_planes, 1, stride, 0, bias=False) or None

    def forward(self, x):
        if not self.equalInOut:
            x = F.relu(self.bn1(x))
            out = self.conv1(x)
        else:
            out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        return (x if self.equalInOut else self.convShortcut(x)) + out


class WideResNet(nn.Module):
    """Canonical WideResNet-d-k for CIFAR (default WRN-40-2: depth=40, widen_factor=2)."""

    def __init__(self, depth=40, widen_factor=2, n_classes=10):
        super().__init__()
        assert (depth - 4) % 6 == 0
        n = (depth - 4) // 6
        nStages = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]
        self.conv1 = nn.Conv2d(3, nStages[0], 3, 1, 1, bias=False)
        self.block1 = self._make_layer(n, nStages[0], nStages[1], 1)
        self.block2 = self._make_layer(n, nStages[1], nStages[2], 2)
        self.block3 = self._make_layer(n, nStages[2], nStages[3], 2)
        self.bn1 = nn.BatchNorm2d(nStages[3])
        self.fc = nn.Linear(nStages[3], n_classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    @staticmethod
    def _make_layer(nb_layers, in_planes, out_planes, stride):
        return nn.Sequential(*[WideBasicBlock(i == 0 and in_planes or out_planes, out_planes, i == 0 and stride or 1)
                               for i in range(nb_layers)])

    def forward(self, x):
        out = self.conv1(x)
        out = self.block3(self.block2(self.block1(out)))
        out = F.relu(self.bn1(out)).mean(dim=(2, 3))
        return self.fc(out)


# ---------------------------------------------------------------- patch models
class PatchEmbed(nn.Module):
    def __init__(self, patch, dim):
        super().__init__()
        self.proj = nn.Conv2d(3, dim, patch, patch)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)  # B,N,D


class MLP(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, h), nn.Linear(h, d)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class ViTBlock(nn.Module):
    def __init__(self, d, heads, mlp):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = MLP(d, mlp)

    def forward(self, x):
        h = self.n1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.n2(x))


class ViT(nn.Module):
    def __init__(self, patch=4, dim=192, depth=6, heads=3, mlp=384, n_classes=10, img=32):
        super().__init__()
        self.embed = PatchEmbed(patch, dim)
        n = (img // patch) ** 2
        self.pos = nn.Parameter(torch.randn(1, n, dim) * 0.02)
        self.blocks = nn.Sequential(*[ViTBlock(dim, heads, mlp) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        x = self.embed(x) + self.pos
        x = self.norm(self.blocks(x))
        return self.head(x.mean(1))


class MixerBlock(nn.Module):
    def __init__(self, n, d, tok, ch):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.tok, self.ch = MLP(n, tok), MLP(d, ch)

    def forward(self, x):
        x = x + self.tok(self.n1(x).transpose(1, 2)).transpose(1, 2)
        return x + self.ch(self.n2(x))


class Mixer(nn.Module):
    def __init__(self, patch=4, dim=192, depth=8, tok=128, ch=512, n_classes=10, img=32):
        super().__init__()
        self.embed = PatchEmbed(patch, dim)
        n = (img // patch) ** 2
        self.blocks = nn.Sequential(*[MixerBlock(n, dim, tok, ch) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        x = self.norm(self.blocks(self.embed(x)))
        return self.head(x.mean(1))


class S4DLayer(nn.Module):
    """Diagonal linear SSM (S4D-Lin init) applied bidirectionally via FFT convolution."""

    def __init__(self, d, n_state=32, L=64):
        super().__init__()
        self.L = L
        log_dt = torch.rand(d) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
        self.log_dt = nn.Parameter(log_dt)
        self.log_A_real = nn.Parameter(torch.log(0.5 * torch.ones(d, n_state // 2)))
        self.A_imag = nn.Parameter(math.pi * torch.arange(n_state // 2).float().repeat(d, 1))
        self.C = nn.Parameter(torch.randn(2, d, n_state // 2, 2) * 0.5 ** 0.5)
        self.D = nn.Parameter(torch.randn(d))

    def kernel(self):
        dt = torch.exp(self.log_dt)[:, None]
        A = torch.complex(-torch.exp(self.log_A_real), self.A_imag)
        dtA = A * dt
        pos = torch.arange(self.L, device=dtA.device)
        Kexp = torch.exp(dtA[..., None] * pos)  # d,n,L
        C = torch.view_as_complex(self.C.contiguous())  # 2,d,n
        C = C * (torch.exp(dtA) - 1.0) / A
        K = 2 * torch.einsum("kdn,dnl->kdl", C, Kexp).real  # 2,d,L
        return K

    def forward(self, u):  # u: B,L,D
        orig_dtype = u.dtype
        B, L, D = u.shape
        K = self.kernel().float()
        u_ = u.float().transpose(1, 2)  # B,D,L
        n = 2 * L
        Uf = torch.fft.rfft(u_, n=n)
        y_f = torch.fft.irfft(Uf * torch.fft.rfft(K[0], n=n), n=n)[..., :L]
        y_b = torch.fft.irfft(torch.fft.rfft(u_.flip(-1), n=n) * torch.fft.rfft(K[1], n=n), n=n)[..., :L].flip(-1)
        y = y_f + y_b + u_ * self.D.float()[:, None]
        return y.transpose(1, 2).to(orig_dtype)


class SSMBlock(nn.Module):
    def __init__(self, d, L):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.ssm = S4DLayer(d, L=L)
        self.gate = nn.Linear(d, d)
        self.mlp = MLP(d, 2 * d)

    def forward(self, x):
        h = self.n1(x)
        x = x + self.ssm(h) * torch.sigmoid(self.gate(h))
        return x + self.mlp(self.n2(x))


class SSM(nn.Module):
    def __init__(self, patch=4, dim=192, depth=6, n_classes=10, img=32):
        super().__init__()
        self.embed = PatchEmbed(patch, dim)
        L = (img // patch) ** 2
        self.blocks = nn.Sequential(*[SSMBlock(dim, L) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)

    def forward(self, x):
        x = self.norm(self.blocks(self.embed(x)))
        return self.head(x.mean(1))


def make_model(arch):
    net = {
        "cnn": lambda: ResNet(width=32),
        "wrn40_2": lambda: WideResNet(depth=40, widen_factor=2),
        "vit": ViT,
        "mixer": Mixer,
        "ssm": SSM,
    }[arch]()
    return nn.Sequential(Normalize(CIFAR_MEAN, CIFAR_STD), net)
