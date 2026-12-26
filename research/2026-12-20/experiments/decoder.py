"""Causal waveform decoder with an optional training-only amplitude growth model."""
import torch
from torch import nn
from torch.nn import functional as F

from experiments.response import ResponseHead, log_likelihood, response


LENGTHS = (4,12,20)
KINDS = ("ordered","growth","flat","flexible","mix")


def tokenize(physical):
    """3 channels, one 25-sample patch per token, each independent of future patches."""
    if physical.ndim!=3 or physical.shape[1]!=3 or physical.shape[2] not in (100,300,500):
        raise ValueError("Pass a 1, 3 or 5 second prefix at 100 Hz")
    b = physical.shape[0]
    # Form a normalized patch and its level relative to the running signal.
    # Double precision avoids cancellation for traces with a large DC offset.
    x = (physical.double()-physical[:,:,:1].double()).reshape(b,3,-1,25).transpose(1,2)
    loc = x.mean(-1)
    resid = x-loc.unsqueeze(-1)
    n = torch.arange(1,x.shape[1]+1,device=x.device,dtype=x.dtype)[None,:,None]
    mu = loc.cumsum(1)/n
    var = (x.square().mean(-1).cumsum(1)/n-mu.square()).clamp_min(0.)
    overall = var.mean(-1,keepdim=True).clamp_min(1.e-30).sqrt()
    c = resid.square().mean(-1).clamp_min(1.e-30).sqrt()
    peak = resid.abs().amax(-1).clamp_min(1.e-15)
    scale = c.square().mean(-1,keepdim=True).sqrt()
    shape = (resid/scale.unsqueeze(-1)).flatten(2)
    features = torch.cat((shape, ((loc-mu)/overall).clamp(-15.,15.), (scale/overall).log10(),
                          (c/scale).log10(), (peak/scale).log10()),-1)
    return features.float()


class Block(nn.Module):
    """Pre-norm decoder block. No normalization across tokens or records."""
    def __init__(self,d):
        super().__init__()
        self.first = nn.LayerNorm(d)
        self.qkv = nn.Linear(d,3*d)
        self.proj = nn.Sequential(nn.Linear(d,d),nn.Dropout(.1))
        self.ff = nn.Sequential(nn.LayerNorm(d),nn.Linear(d,3*d),nn.GELU(),
                                nn.Linear(3*d,d),nn.Dropout(.1))

    def forward(self,x):
        b,n,d = x.shape
        q,k,v = self.qkv(self.first(x)).reshape(b,n,3,4,d//4).permute(2,0,3,1,4).unbind(0)
        y = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x+self.proj(y.transpose(1,2).reshape(b,n,d))
        return x+self.ff(x)


def late_gain(mag,beta,floor,knee,seconds):
    """Expected gain in the magnitude-dependent response, relative to M3.5."""
    shift = 2*torch.log10(5./seconds)
    return response(mag,beta,floor,knee+shift)-response(mag,beta,floor,knee)


class Decoder(nn.Module):
    def __init__(self,n_static,base_prior,kind,d=64):
        super().__init__()
        if kind not in KINDS or d%4:
            raise ValueError("Invalid decoder")
        self.kind = kind
        self.embed = nn.Linear(85,d)
        self.position = nn.Parameter(torch.randn(1,20,d)*.08)
        self.stack = nn.Sequential(*[Block(d) for _ in range(3)],nn.LayerNorm(d))
        ni = 2*d+8+n_static+3+int(kind=="mix")
        self.hidden = nn.Sequential(nn.Linear(ni,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.1),
                                    nn.Linear(128,128),nn.LayerNorm(128),nn.SiLU(),nn.Dropout(.1))
        if kind=="mix":
            from models import MixtureHead
            self.head = MixtureHead(128)
        else:
            self.head = ResponseHead(128,base_prior,"static")
        # All ordered variants share initialization, including unused readout channels.
        self.growth = nn.Linear(128,23)
        self.register_buffer("seconds",torch.tensor([1.,3.,5.]))

    def forward(self,tokens,amp,inv,station):
        """Consume one, two or three successive prefixes. Caller supplies no future target."""
        if tokens.ndim!=3 or tokens.shape[1] not in LENGTHS or tokens.shape[-1]!=85:
            raise ValueError("Invalid waveform tokens")
        b,n,_ = tokens.shape
        k = LENGTHS.index(n)+1
        if amp.shape!=(b,k) or inv.shape!=(b,k,8) or station.ndim!=2 or station.shape[0]!=b:
            raise ValueError("Prefix measurements and tokens disagree")
        x = self.stack(self.embed(tokens)+self.position[:,:n])
        read = torch.stack([torch.cat((x[:,i-1],x[:,:i].mean(1)),1) for i in LENGTHS[:k]],1)
        dt = torch.arange(k,device=x.device)[None].expand(b,-1)
        features = [read,inv,station[:,None,:].expand(-1,k,-1),F.one_hot(dt,3).float()]
        if self.kind=="mix":
            features.append((amp[:,:,None]+6.)*.5)
        h = self.hidden(torch.cat(features,-1).flatten(0,1))
        a = amp.flatten()
        if self.kind=="mix":
            return self.head(h,a),None
        law = self.head(h,a,dt.flatten())
        if self.kind=="ordered":
            return law,None
        v = self.growth(h)
        intercept, sd = v[:,:1], .04+F.softplus(v[:,1:2])
        if self.kind=="growth":
            g = late_gain(law.bins, law.beta, law.floor, law.knee, self.seconds[dt.flatten(),None])
        elif self.kind=="flexible":
            h2 = v[:,2:] @ self.head.basis
            g = h2-h2[:,40:41]
        else:
            g = torch.zeros_like(law.loc)
        return law,(intercept+g,sd)

    def terms(self,output,y,amp):
        """Use late RMS minus current RMS as an auxiliary target only at training."""
        law,par = output
        if amp.shape!=(len(y),3):
            raise ValueError("Training needs all three deadlines")
        target = y.repeat_interleave(3)
        if self.kind=="mix":
            from experiments.local_fit import neg_ll
            nll = neg_ll(law,"mix",target,None,None)
            return torch.stack([nll,*[torch.zeros_like(nll) for _ in range(3)]])
        base = law.losses(target)
        extra = torch.zeros_like(base[:1])
        if par is not None:
            index = ((target+.5)*10).round().long().clamp(0,100)[:,None]
            loc,sd = par
            pred = loc.gather(1,index).reshape(-1,3)[:,:2]
            obs = amp[:,2:]-amp[:,:2]
            extra = -log_likelihood(obs,pred,sd.reshape(-1,3)[:,:2]).mean().reshape(1)
        return torch.cat((base,extra))

    def masses(self,output):
        law,_ = output
        if self.kind!="mix":
            return law.p
        edges = torch.arange(-5,97,dtype=torch.float32,device=self.seconds.device)/10-.05
        f = law.cdf(edges)
        return (f[:,1:]-f[:,:-1]).clamp_min(0.)
