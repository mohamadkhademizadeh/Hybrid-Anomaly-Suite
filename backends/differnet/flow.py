import torch, torch.nn as nn, math

class ActNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.initialized=False
        self.bias = nn.Parameter(torch.zeros(1,d))
        self.log_scale = nn.Parameter(torch.zeros(1,d))
        self.eps = eps
    def initialize(self, x):
        with torch.no_grad():
            mu = x.mean(0, keepdim=True)
            sd = x.std(0, keepdim=True)+self.eps
            self.bias.data = -mu
            self.log_scale.data = torch.log(1.0/sd)
    def forward(self, x):
        if not self.initialized:
            self.initialize(x); self.initialized=True
        z = (x + self.bias) * torch.exp(self.log_scale)
        logdet = self.log_scale.sum(1)
        return z, logdet

class AffineCoupling(nn.Module):
    def __init__(self, d, hidden=512):
        super().__init__(); self.d=d
        m = torch.zeros(d); m[::2]=1.0; self.register_buffer('mask', m)
        self.nn = nn.Sequential(
            nn.Linear(d, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, d*2)
        )
    def forward(self, x):
        x1 = x * self.mask
        h = self.nn(x1)
        s, t = h.chunk(2, dim=1)
        s = torch.tanh(s)
        y = x1 + (1-self.mask) * (x*torch.exp(s)+t)
        logdet = ((1-self.mask)*s).sum(1)
        return y, logdet

class FlowStep(nn.Module):
    def __init__(self, d, hidden=512):
        super().__init__()
        self.act = ActNorm(d)
        self.coup = AffineCoupling(d, hidden)
        self.register_buffer('perm', torch.randperm(d))
    def forward(self, x):
        z, ld1 = self.act(x)
        z = z[:, self.perm]
        z, ld2 = self.coup(z)
        return z, ld1+ld2

class RealNVP(nn.Module):
    def __init__(self, d, n_blocks=8, hidden=512):
        super().__init__()
        self.blocks = nn.ModuleList([FlowStep(d, hidden) for _ in range(n_blocks)])
    def forward(self, x):
        logdet = 0.0; z=x
        for b in self.blocks:
            z, ld = b(z); logdet = logdet + ld
        log_pz = -0.5*(z*z + math.log(2*math.pi)).sum(1)
        log_px = log_pz + logdet
        return z, log_px
