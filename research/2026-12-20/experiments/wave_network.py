"""CPU-only temporal encoder for a single prefix. No batch-dependent inference."""
from __future__ import annotations

from dataclasses import dataclass
from time import monotonic
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments import wave_design as wd
from experiments import wave_tokens as wt
from experiments.local_fit import digest_array

TIMES = (1, 3, 5)
MODES = ("paired_loss", "positive", "signed")


class Network(nn.Module):
    """Use one shape trunk and either a nuisance head or amplitude-slope readout."""

    def __init__(self, nsite, mode):
        super().__init__()
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.temporal = nn.Sequential(
            nn.Conv1d(len(wt.NAMES), 32, 3, padding=1), nn.SiLU(),
            nn.Conv1d(32, 32, 3, padding=2, dilation=2), nn.SiLU(),
            nn.Conv1d(32, 32, 3, padding=4, dilation=4), nn.SiLU())
        self.body = nn.Sequential(nn.Linear(96+nsite+3, 64), nn.LayerNorm(64), nn.SiLU(),
                                  nn.Linear(64, 32), nn.SiLU())
        self.scalar = nn.Linear(32, 1)
        nn.init.zeros_(self.scalar.weight)
        nn.init.constant_(self.scalar.bias, math.atanh(.5) if mode == "signed" else 0.)
        if self.mode == "paired_loss":
            self.magnitude = nn.Sequential(nn.Linear(34, 64), nn.SiLU(), nn.Linear(64, 32), nn.SiLU())
        self.readout = nn.Linear(32, 3)

    def forward(self, tokens, site, a, j):
        if (j not in range(3) or tokens.ndim != 3 or tokens.shape[1:] != (10*TIMES[j], len(wt.NAMES))
                or len(site) != len(tokens) or a.shape != (len(site),)):
            raise ValueError("Invalid single-prefix inputs")
        x = self.temporal(tokens.transpose(1, 2))
        time = site.new_zeros((len(site), 3))
        time[:, j] = 1.
        u = self.body(torch.cat((x.mean(2), x.amax(2), x[:, :, -1], site, time), dim=1))
        h = self.scalar(u).squeeze(1)
        if self.mode == "paired_loss":
            u = self.magnitude(torch.cat((u, a[:, None], (a-h)[:, None]), dim=1))
            location = 0.
        else:
            h = 2. * (torch.sigmoid(h) if self.mode == "positive" else torch.tanh(h))
            location = h*a
        m, left, right = self.readout(u).unbind(dim=1)
        m = m+location
        return torch.stack((m-F.softplus(left), m, m+F.softplus(right)), dim=1), h, u


def pinball(q, y):
    errors = y[:, None] - q
    tau = q.new_tensor([.1, .5, .9])
    return torch.maximum(tau*errors, (tau-1.)*errors).mean()


def nuisance_loss(a, h, group, size, n, groups, paired):
    """Uniform mean of event losses in expectation for batches of equal target size.

    Singletons and duplicate station visits train the main predictor only. Every
    eligible group is present in exactly one batch per epoch. No detached means.
    """
    if not groups:
        return h.sum()*0.
    residual = a-h
    if paired:
        sums = torch.zeros_like(size).index_add(0, group, residual)
        residual = residual - (sums/size)[group]
    w = size[group]
    return ((residual.square()/w) * (w > 1)).sum() * (n/(groups*len(a)))


@dataclass
class Packet:
    index: torch.Tensor
    group: torch.Tensor
    size: torch.Tensor


def block_batches(order, sizes, rng, batch=512):
    """Pack whole groups. The last batch may be smaller than the target."""
    sizes = np.asarray(sizes)
    order = np.asarray(order)
    if (order.ndim != 1 or not len(order) or sizes.ndim != 1 or sizes.dtype.kind not in "iu"
            or sizes.sum() != len(order) or batch < 1 or (sizes < 1).any()
            or not np.array_equal(np.sort(order), np.arange(len(order)))):
        raise ValueError("Invalid training partition")
    starts = np.cumsum(sizes)-sizes
    shuffle = rng.permutation(len(sizes))
    counts = sizes[shuffle]
    lengths = np.cumsum(counts)
    step = np.repeat(starts[shuffle] - (lengths-counts), counts)
    ix = order[step + np.arange(len(order))]
    cursor = start = 0
    while start < len(sizes):
        stop = min(len(sizes), int(np.searchsorted(lengths, cursor+batch)) + 1)
        if 0 < len(order)-lengths[stop-1] < batch//4:
            stop = len(sizes)
        ns = counts[start:stop]
        end = int(lengths[stop-1])
        index = torch.as_tensor(ix[cursor:end], dtype=torch.long)
        group = torch.from_numpy(np.repeat(np.arange(len(ns)), ns))
        yield Packet(index, group, torch.as_tensor(ns, dtype=torch.float32))
        cursor, start = end, stop


def packet_plan(ids, groups, arm):
    if groups is None:
        return np.arange(len(ids)), np.ones(len(ids), dtype=int)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Repeated neural training row")
    joined = np.r_[groups.ids(arm), np.setdiff1d(ids, groups.rows)]
    key = np.argsort(ids)
    if not np.array_equal(ids[key], np.sort(joined)):
        raise ValueError("Group outside the fitting role")
    order = key[np.searchsorted(ids[key], joined)]
    sizes = np.r_[groups.counts, np.ones(len(ids)-len(groups.rows), dtype=int)]
    return order, sizes


@dataclass
class Input:
    """All lookups are scoped to the requested rows and a single deadline."""
    tokens: tuple
    site: np.ndarray
    a: np.ndarray

    def rows(self, ids, j):
        return tuple(torch.as_tensor(v, dtype=torch.float32) for v in (
            self.tokens[j][ids], self.site[ids], self.a[ids, j]))


def mean_std(x, axes):
    return x.mean(axes), x.std(axes, unbiased=False).clamp_min(.001)


def normalize(values, stats):
    x, site, a = values
    mu, scale, s, d, center = stats
    return ((x-mu)/scale).clamp(-8., 8.), ((site-s)/d).clamp(-8., 8.), a-center


def training_inputs(source, ids, groups, arm):
    features, stats = [], []
    # The amplitude origin is shared across arms, never an outer-test statistic.
    order, _ = packet_plan(ids, groups, "ordinary")
    for j in range(3):
        v = source.rows(ids, j)
        x, site, a = v
        center = a.mean()
        if groups is not None and len(groups.rows):
            w = torch.as_tensor(groups.weight, dtype=a.dtype)
            center = (a[order[:len(w)]] * w).sum()/w.sum()
        params = (*mean_std(x, (0, 1)), *mean_std(site, (0,)), center)
        stats.append(params)
        features.append(normalize(v, params))
    return features, stats


@dataclass
class Trained:
    net: Network
    stats: list
    center: torch.Tensor
    trace: dict

    def save(self, file):
        torch.save(dict(weights=self.net.state_dict(), stats=self.stats, center=self.center,
                        mode=self.net.mode, site=self.net.body[0].in_features-99), file)

    @classmethod
    def restore(cls, file):
        item = torch.load(file, map_location="cpu", weights_only=True)
        net = Network(item["site"], item["mode"])
        net.load_state_dict(item["weights"])
        return cls(net.eval(), item["stats"], item["center"], {})

    @torch.inference_mode()
    def predict(self, source, ids, j, batch=1024):
        if self.net.training:
            raise ValueError("Inference requires a frozen model")
        outputs = []
        for start in range(0, len(ids), batch):
            idx = ids[start:start+batch]
            x, site, a = normalize(source.rows(idx, j), self.stats[j])
            q, h, u = self.net(x, site, a, j)
            q = q+self.center
            if self.net.mode == "paired_loss":
                vals = torch.cat((q[:, 1:2], h[:, None], (a-h)[:, None], u), 1)
            else:
                vals = torch.cat((q, h[:, None]), 1)
            outputs.append(vals.numpy())
        matrix = np.concatenate(outputs)
        if not np.isfinite(matrix).all():
            raise ArithmeticError("Invalid neural features")
        return matrix



def step_loss(main, aux, n, batch):
    # Rows have the same coefficient and complete eligible events have the
    # same auxiliary coefficient even when groups make packet sizes unequal.
    return (main + .1*aux)*(n/batch)


def train(source, ids, labels, seed, mode, groups=None, arm="ordinary", epochs=8, batch=512):
    if (len(ids) < 2 or len(np.unique(ids)) != len(ids) or labels.shape != ids.shape
            or not np.isfinite(labels).all() or not 1 <= epochs <= 8 or arm not in wd.ARMS
            or (mode == "paired_loss") != (groups is not None)
            or (groups is None and arm != "ordinary")):
        raise ValueError("Invalid training design")
    start = monotonic()
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(seed)
    x, stats = training_inputs(source, ids, groups, arm)
    y = torch.as_tensor(labels, dtype=torch.float32)
    center = y.mean()
    target = y-center
    net = Network(source.site.shape[1], mode)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.002, weight_decay=.01)
    order, sizes = packet_plan(ids, groups, arm)
    trace = dict(seed=int(seed), losses=[], updates=[], rows=digest_array(ids),
                 sizes=digest_array(sizes), order=digest_array(order))
    for _ in range(epochs):
        count = steps = 0
        epoch_losses = np.zeros(2)
        for packet in block_batches(order, sizes, rng, batch):
            optimizer.zero_grad(set_to_none=True)
            ix = packet.index
            main, aux = 0., target.new_zeros(())
            for j in range(3):
                tx, site, a = (v[ix] for v in x[j])
                q, h, _ = net(tx, site, a, j)
                main = main + pinball(q, target[ix])/3.
                if groups is not None:
                    aux = aux + nuisance_loss(a, h, packet.group, packet.size, len(y),
                                              len(groups.counts), arm != "ordinary")/3.
            loss = step_loss(main, aux, len(ix), batch)
            if not torch.isfinite(loss):
                raise ArithmeticError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            optimizer.step()
            epoch_losses += len(ix)*np.array([main.item(), aux.item()])
            count += len(ix)
            steps += 1
        if count != len(y):
            raise ArithmeticError("Omitted training records")
        trace["losses"].append((epoch_losses/count).tolist())
        trace["updates"].append(steps)
    trace["elapsed"] = monotonic()-start
    return Trained(net.eval(), stats, center, trace)
