"""Budgeted Shake-Shake SGD. CUDA graph contains forward/backward, not data or LR."""

import math

import torch
from torch.nn import functional as F


def crop_flip(images, pad=4):
    # The TF AutoAugment reference samples [0, 2*pad), on normalized inputs.
    n = len(images)
    device = images.device
    offsets = torch.randint(2*pad, (n, 2), device=device)
    flip = torch.rand((n, 1, 1), device=device) < .5
    axis = torch.arange(32, device=device)
    rows = axis[None, :, None] + offsets[:, 0, None, None]
    cols = torch.where(flip, 31 - axis, axis) + offsets[:, 1, None, None]
    padded = F.pad(images, (pad,)*4).permute(0, 2, 3, 1)
    return padded[torch.arange(n, device=device)[:, None, None], rows, cols].permute(0, 3, 1, 2)


def cutout_(batch, size):
    centers = torch.randint(32, (len(batch), 2), device=batch.device)
    delta = torch.arange(32, device=batch.device) - centers[:, :, None]
    inside = (delta >= -size//2) & (delta < size//2)
    batch.masked_fill_((inside[:, 0, :, None] & inside[:, 1, None, :])[:, None], 0)


def cosine(peak, step, total):
    return peak * .5 * (1 + math.cos(math.pi * step / total))


def shake_lr(cfg, step):
    # Exactly match the already completed prefix for BOTH members of the pair.
    # Phase is a fraction of pi, not a training budget.
    end = cfg["optimizer_steps"]
    if not 0 <= step <= end:
        raise ValueError("Step exceeds training budget")
    fraction = step / end
    join = cfg["decay_start_epoch"] / cfg["epochs"]
    phase = cfg["prefix_phase"]
    if fraction <= join:
        return cosine(cfg["lr"], fraction * phase, join)
    return cosine(cosine(cfg["lr"], phase, 1), fraction-join, 1-join)


class ShakeTrainer:
    def __init__(self, model, cfg):
        self.model = model
        self.cfg = cfg
        self.optimizer = torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=cfg["momentum"],
                                         nesterov=True, fused=True)
        self.graph = None

    def _grad(self):
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = self.model(self.images)
            loss = F.cross_entropy(z, self.labels)
        loss.backward()
        # TF adds L2 to the objective BEFORE clipping, for all trainable variables.
        params = list(self.model.parameters())
        with torch.no_grad():
            torch._foreach_add_([p.grad for p in params], params, alpha=self.cfg["weight_decay"])
            if self.cfg["clip_norm"]:
                torch.nn.utils.clip_grad_norm_(params, self.cfg["clip_norm"], foreach=True)
        return torch.stack((loss.detach(), (z.detach().argmax(1) == self.labels).sum().float()))

    def _capture(self, x, y):
        # Warm-up must not train on a batch twice, skew BN or advance the shake RNG.
        self.images, self.labels = x.clone(), y.clone()
        rng = torch.cuda.get_rng_state()
        buffers = [(b, b.clone()) for b in self.model.buffers()]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                self._grad()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self.statistics = self._grad()
        torch.cuda.current_stream().wait_stream(stream)
        for b, prior in buffers:
            b.copy_(prior)
        torch.cuda.set_rng_state(rng)

    def epoch(self, pair, epoch, policy):
        self.model.train()
        images, labels = pair
        cfg = self.cfg
        steps, bs = cfg["steps_per_epoch"], cfg["batch_size"]
        totals = torch.zeros(2, device=images.device)
        order = torch.randperm(len(images), device=images.device)[:steps*bs]
        for i, indices in enumerate(order.split(bs), 1):
            batch = crop_flip(images[indices], cfg["crop_pad"])
            if policy is not None:
                batch = policy(batch)
            if cfg["cutout"]:
                cutout_(batch, cfg["cutout"])
            y = labels[indices]
            if self.graph is None:
                self._capture(batch, y)
            self.images.copy_(batch)
            self.labels.copy_(y)
            self.graph.replay()  # fills static .grad buffers; do not clear them outside the graph
            step = (epoch-1)*steps + i
            lr = shake_lr(cfg, step)
            self.optimizer.param_groups[0]["lr"] = lr
            self.optimizer.step()
            totals.add_(self.statistics)
        loss, correct = totals.tolist()
        return loss/steps, correct/(steps*bs), lr
