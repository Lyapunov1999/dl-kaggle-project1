"""RegMixup ablation on the fixed Airbench 96-small schedule.

Pinto et al., NeurIPS 2022, https://github.com/FrancescoPinto/RegMixup
Unlike ordinary MixUp, the original examples also contribute to every step.
"""

import time

import numpy as np
import torch
from torch.nn import functional as F


def paired_loss(logits, labels, permutation, lam, smoothing):
    """Half original CE, half interpolated CE, summed over B (not 2B)."""
    clean, mixed = logits.float().chunk(2)

    def ce(scores, targets):
        return F.cross_entropy(scores, targets, label_smoothing=smoothing, reduction="sum")

    return .5 * (ce(clean, labels) + lam * ce(mixed, labels)
                 + (1 - lam) * ce(mixed, labels[permutation]))


def train_paired(model, loader, dev, config, writer, file):
    from train_airbench import utils

    opt, steps = config["opt"], config["steps"]
    # Match upstream's summed-loss Nesterov update and separate BN bias rate.
    scale = 1024 * (1 + 1 / (1 - opt["momentum"]))
    lr = opt["lr"] / scale
    decay = opt["weight_decay"] * loader.batch_size / scale
    groups = []
    for norm, rate in [(True, lr * opt["bias_scaler"]), (False, lr)]:
        params = [p for k, p in model.named_parameters() if p.requires_grad and ("norm" in k) == norm]
        groups.append(dict(params=params, lr=rate, weight_decay=decay / rate))
    optimizer = torch.optim.SGD(groups, momentum=opt["momentum"], nesterov=True)
    warmup = int(config["lr_peak"] * steps)

    def multiplier(step):
        if step < warmup:
            return .2 + .8 * step / warmup
        return (steps - step) / (steps - warmup)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    average = utils.LookaheadState(model)
    # Keep the original augmentation/shuffle generator independent of pairing.
    rng = np.random.default_rng(config["seed"])
    pairs = torch.Generator(device="cuda").manual_seed(config["seed"] + 1)
    alpha = config["regmixup_alpha"]
    utils.init_whitening_conv(model[0], loader.normalize(loader.images[:5000]))
    step, elapsed = 0, 0.
    for epoch in range(1, int(opt["train_epochs"]) + 1):
        model.train()
        model[0].bias.requires_grad_(epoch <= opt["whiten_bias_epochs"])
        start = time.perf_counter()
        for images, labels in loader:
            lam = float(rng.beta(alpha, alpha))
            index = torch.randperm(len(labels), device=labels.device, generator=pairs)
            mixed = torch.lerp(images[index], images, lam)
            optimizer.zero_grad(set_to_none=True)
            logits = model(torch.cat((images, mixed)))
            loss = paired_loss(logits, labels, index, lam, opt["label_smoothing"])
            loss.backward()
            optimizer.step()
            scheduler.step()
            step += 1
            if step % 5 == 0:
                average.update(model, decay=.95 ** 5 * (step / steps) ** 3)
            if step == steps:
                average.update(model, decay=1.)
        batch_loss = loss.item() / len(labels)
        if not np.isfinite(batch_loss):
            raise RuntimeError("Non-finite training loss")
        batch_acc = (logits[:len(labels)].detach().argmax(1) == labels).float().mean().item()
        elapsed += time.perf_counter() - start
        val = utils.evaluate(model, dev)
        tta = utils.evaluate(model, dev, 2) if step == steps else None
        writer.writerow((epoch, batch_loss, batch_acc, val, tta, elapsed))
        file.flush()
        print(f"Epoch {epoch}: loss={batch_loss:.4f} val={val:.2%} TTA={tta} train={elapsed:.1f}s", flush=True)
    if step != steps:
        raise RuntimeError("Step count does not match the fixed 96-small recipe")
