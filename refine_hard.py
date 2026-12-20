"""Continue one course-trained 96-small, prioritizing shared in-sample errors."""

import argparse
from contextlib import contextmanager
import csv
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from audit_generalization import load_series
from benchmark_recipe import augment_view
from experiment import make_run_dir, write_json
from fast_cifar import augment_batch
from frozen_hard import metric
from mine_recent import RECENT, read_source
from score_airbench import predict_logits
from train_accuracy import read_json, sha256


def learning_rate(step, total, peak):
    return peak * (.02 + .98 * (1 + math.cos(math.pi * step / total)) / 2)


def cohorts(rows):
    missed = torch.tensor([int(r["clean_misses"]) for r in rows])
    hard = torch.tensor([int(r["oof_misses"]) >= 2 for r in rows])
    return {"training_hard": hard, "extreme": torch.tensor([r["extreme"] == "1" for r in rows]),
            "any_miss": missed > 0, "repeated": missed >= 2, "all_three": missed == 3,
            "unstable": torch.tensor([int(r["crop_misses_of_18"]) >= 5 for r in rows])}


def rival_targets(records, labels):
    """Most frequent wrong answer across the training-only out-of-fold snapshots."""
    votes = torch.tensor([[int(r[f"pred{epoch}"]) for epoch in (12, 15, 18)] for r in records])
    counts = F.one_hot(votes, 10).sum(1)
    counts.scatter_(1, labels[:, None], 0)
    amount, rival = counts.max(1)
    return rival, amount >= 2


def contrast_rival(logits, labels, rivals, mask):
    truth = logits.float().gather(1, labels[:, None]).squeeze(1)
    competitor = logits.float().gather(1, rivals[:, None]).squeeze(1)
    return F.softplus(1.5 + competitor - truth) * mask


def random_style(x, mean, std):
    """Draw a single photometric operation per image, in unnormalized RGB."""
    rgb = (x.float() * std + mean).clamp(0, 1)
    op = torch.randint(0, 6, (len(x), 1, 1, 1), device=x.device)
    amount = torch.rand(len(x), 1, 1, 1, device=x.device)
    gray = rgb.mean(1, keepdim=True)
    lo, hi = rgb.amin((2, 3), keepdim=True), rgb.amax((2, 3), keepdim=True)
    adjusted = torch.where(op == 0, gray, rgb)
    adjusted = torch.where(op == 1, (rgb - lo) / (hi - lo).clamp_min(.1), adjusted)
    adjusted = torch.where(op == 2, torch.where(rgb > .7, 1 - rgb, rgb), adjusted)
    adjusted = torch.where(op == 3, (rgb * 15).round() / 15, adjusted)
    adjusted = torch.where(op == 4, (1.7 * rgb - .7 * gray).clamp(0, 1), adjusted)
    return ((torch.lerp(rgb, adjusted, amount) - mean) / std).to(x.dtype)


@contextmanager
def sharpness_step(model, rho):
    """Temporarily perturb parameters along the gradient; keep only clean BN statistics."""
    params = [p for p in model.parameters() if p.grad is not None]
    if not params or not math.isfinite(rho) or rho <= 0:
        raise ValueError("SAM requires gradients and a positive, finite radius")
    # The scalar AMP scale cancels in the normalized gradient. Save the original
    # weights, rather than subtracting the update, for exact FP32 restoration.
    with torch.no_grad():
        norm = torch.stack([p.grad.norm() for p in params]).norm()
        if not torch.isfinite(norm):
            raise FloatingPointError("Non-finite gradient on first SAM pass")
        saved = [(t, t.clone()) for t in [*params, *model.buffers()]]
        scale = rho / norm.clamp_min(1e-12)
    try:
        with torch.no_grad():
            for p in params:
                p.add_(p.grad * scale)
        yield
    finally:
        with torch.no_grad():
            for t, original in saved:
                t.copy_(original)


def class_contrast(features, labels, temperature=.1):
    """One view per image; use other same-label batch members as positives (Khosla et al.)."""
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("Invalid contrastive temperature")
    if len(labels) < 2:
        return features.float().sum(1) * 0
    with torch.autocast(device_type=features.device.type, enabled=False):
        unit = F.normalize(features.float(), dim=1)
        logits = (unit @ unit.T) / temperature
        diagonal = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
        positive = (labels[:, None] == labels[None, :]) & ~diagonal
        count = positive.sum(1)
        norm = logits.masked_fill(diagonal, -torch.inf).logsumexp(1)
        mean_positive = logits.masked_fill(~positive, 0.).sum(1) / count.clamp_min(1)
        return (norm - mean_positive).masked_fill(count == 0, 0.)


def neighbor_loss(features, labels, reliable, temperature=.07):
    """Penalize low probability mass on other reliable classmates in this minibatch."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid neighborhood temperature")
    with torch.autocast(device_type=features.device.type, enabled=False):
        z = features.float()
        unit = F.normalize(z - z.detach().mean(0))
        affinity = (unit @ unit.detach().T) / temperature
        allowed = reliable[None, :] & ~torch.eye(len(labels), device=labels.device, dtype=torch.bool)
        same = allowed & (labels[:, None] == labels[None, :])
        # Finite sentinel keeps autograd well defined even for a row without classmates.
        denom = affinity.masked_fill(~allowed, -1e6).logsumexp(1)
        numer = affinity.masked_fill(~same, -1e6).logsumexp(1)
        return (denom - numer).masked_fill(~same.any(1), 0.)


def spatial_challenge(maps, weight, truth, logits):
    """Remove the cell whose absence reduces the true-vs-rival logit gap the most.

    This is exact for global max pooling and a linear head. Only the choice of
    location is detached. Gradients still reach the best remaining responses.
    """
    spatial = maps.flatten(2)
    with torch.no_grad():
        rival = logits.float().scatter(1, truth[:, None], -torch.inf).argmax(1)
        delta = weight[truth].float() - weight[rival].float()
        top = spatial.float().topk(2, dim=2)
        drops = delta * (top.values[:, :, 0] - top.values[:, :, 1])
        impact = drops.new_zeros((len(maps), spatial.shape[2]))
        impact.scatter_add_(1, top.indices[:, :, 0], drops)
        best, cell = impact.max(1)
        active = (logits.argmax(1) == truth) & (best > 0)
        mask = torch.arange(spatial.shape[2], device=maps.device) == cell[:, None]
    return spatial.masked_fill(mask[:, None, :], -torch.inf).amax(2), active


def mix_amplitude(images, donors, alpha):
    """Mix non-DC amplitudes only; retain means, phase and labels of the source."""
    x = torch.fft.rfft2(images.float())
    magnitude = x.abs()
    donor = torch.fft.rfft2(donors.float()).abs()
    gain = torch.lerp(magnitude, donor, alpha) / magnitude.clamp_min(1e-6)
    gain = torch.where(magnitude > 1e-6, gain, 1.)
    gain[:, :, 0, 0] = 1
    return torch.fft.irfft2(x * gain, s=images.shape[-2:]).to(images.dtype)


def validation_panel(run, validation, split, info):
    """Freeze a hard *development* panel before fitting; preserve sampling RNG."""
    vx, vy = validation
    predictions = {}
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for name, root in RECENT.items():
            if (sha256(root / "split.json") != info["split_sha256"] or
                    sha256(root / "96-small/final.pt") != info["models"][name]["sha256"]):
                raise ValueError("Development reviewer changed")
            reviewer, cfg = load_series(root, "96-small", info["split_sha256"])
            predictions[name] = predict_logits(reviewer, vx, cfg).argmax(1)
            del reviewer
    mask = (torch.stack(list(predictions.values())) != vy).sum(0) >= 2
    if int(mask.sum()) != 120:
        raise ValueError("Did not reproduce the 120-image development panel")
    write_json(run / "panel.json", dict(
        reviewer_hashes={k: v["sha256"] for k, v in info["models"].items()},
        predictions={k: v.tolist() for k, v in predictions.items()}, val_ids=split["val_ids"],
        hard_ids=torch.tensor(split["val_ids"])[mask].tolist(), split_sha256=info["split_sha256"]))
    return mask


def selection_key(eligible, val, fit, difficult=None):
    """Prefer eligible epochs. Only change whether development mistakes come first."""
    return (eligible, *((difficult,) if difficult is not None else ()), val, fit)


def train(run, epochs, initial, peak, seed, *, invariance=False, fresh=False, sam=0., supcon=0., related=False,
          distill=0., challenge=0., spectrum=0., evidence_mix=0., dual_selection=False, geometry=False,
          mentor_roots=None, boundary=False, rotation=0., debias=0., neighborhood=0.):
    from train_airbench import build_net, normalized, utils

    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    torch.manual_seed(seed)
    (x, y), (vx, vy), split, records = read_source()
    info = read_json(run / "baseline.json")
    path = run / "fit_diagnosis.csv"
    if (info["diagnosis_sha256"] != sha256(path) or read_json(run / "split.json") != split
            or info["split_sha256"] != sha256(run / "split.json")
            or info["models"][initial]["sha256"] != sha256(RECENT[initial] / "96-small/final.pt")):
        raise ValueError("Mining run changed")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if [int(r["id"]) for r in rows] != split["train_ids"] or [int(r["true_label"]) for r in rows] != y.tolist():
        raise ValueError("Weights not aligned with images")
    groups = cohorts(rows)
    if neighborhood and (challenge or supcon or related):
        raise ValueError("Choose a single feature loss")
    if invariance or sam or supcon or related or distill or challenge or spectrum or evidence_mix or dual_selection or geometry or mentor_roots or boundary or rotation or debias or neighborhood:
        rivals, persistent = (t.cuda() for t in rival_targets(records, y))
        family = "supcon" if supcon else "sam" if sam else "fresh" if fresh else "invariance"
        if distill or related:
            family = "distill" if distill else "related"
        if challenge:
            family = "challenge"
        if spectrum or evidence_mix:
            family = "spectrum" if spectrum else "evidence_mix"
        if dual_selection:
            family = "dual_selection"
        if geometry:
            family = "geometry"
        if boundary:
            family = "boundary"
        if mentor_roots:
            family = "paired_teacher"
        if rotation:
            family = "rotation"
        if debias:
            family = "debias"
        if neighborhood:
            family = "neighborhood"
        run = make_run_dir(run / family)
        write_json(run / "split.json", split)
        print("Run:", run, flush=True)
    folder = run / "96-small"
    if folder.exists():
        raise ValueError("Run already contains a candidate")
    model, base = load_series(RECENT[initial], "96-small", info["split_sha256"])
    # FP32 master weights so small late updates are not rounded away; inference remains upstream FP16.
    model.float()
    model[0].bias.requires_grad_(False)
    pixels = normalized(x, base["mean"], base["std"])
    if fresh:
        torch.manual_seed(seed)
        model = build_net("96-small").float()
        utils.init_whitening_conv(model[0], pixels[:5000])
        mean, std = [torch.tensor(base[k], device="cuda").view(1, 3, 1, 1) for k in ("mean", "std")]
    target = y.cuda()
    w = torch.tensor([float(r["weight"]) for r in rows], device="cuda")
    # Substitute an unoccluded view for the most fragile examples within each batch.
    fragile = (groups["unstable"] | groups["any_miss"]).cuda()
    opt_groups = []
    for bn, rate in [(True, 32.), (False, 1.)]:
        params = [p for name, p in model.named_parameters() if p.requires_grad and ("norm" in name) == bn]
        opt_groups.append(dict(params=params, rate=rate))
    optimizer = torch.optim.SGD(opt_groups, lr=peak, momentum=.85, nesterov=True, fused=True)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    batch = 512
    steps = math.ceil(len(y) / batch) * epochs
    cfg = dict(base, refinement=dict(initial=initial, parent_sha256=info["models"][initial]["sha256"],
               seed=seed, epochs=epochs, steps=steps, batch=batch, peak_lr=peak,
               bn_scale=32, label_smoothing=.12, translate=3, cutout=8, fragile_cutout=0,
               diagnosis_sha256=info["diagnosis_sha256"]))
    if invariance:
        cfg["refinement"].update(rival_margin=1.5, rival_weight=.2, severity=.85,
                                 strong_fraction=.5, fade_last_epochs=6, persistent=int(persistent.sum()))
    if fresh:
        cfg["refinement"].update(initial="scratch", parent_sha256=None, translate=4, cutout=12,
                                 weight_ramp_epochs=10, random_style_fraction=.5, warmup_epochs=5)
    if sam:
        cfg["refinement"]["sam_radius"] = sam
    if distill:
        from oof_distill import non_target_kl, teacher_targets
        teacher, metadata = teacher_targets(records, y, info["split_sha256"], temperature=2.)
        teacher = teacher.cuda()
        cfg["refinement"]["non_target_distillation"] = dict(metadata, coefficient=distill)
    if debias:
        from oof_distill import aligned_logits, bias_prior, debiased_loss
        teacher_logits, metadata = aligned_logits(records, y, info["split_sha256"])
        prior = bias_prior(teacher_logits).cuda()
        cfg["refinement"]["debias"] = dict(metadata, strength=debias, max_gap=4., ordinary_fraction=.5)
    if related:
        from related_train import mine_groups, relative_loss
        pairs, w, extra_w, summary = mine_groups(model, pixels, target, records, run, w)
        cfg["refinement"].update(related_groups=summary, relative_margin=.15, relative_weight=.15)
    if supcon or related:
        # These share the original modules, including all BN buffers. No projection head.
        extractor, head = model[:-2], model[-2:]
    if supcon:
        cfg["refinement"].update(supcon=supcon, temperature=.1, projection_head=False)
    if neighborhood:
        early, late, head = model[:4], model[4:-2], model[-2:]
        reliable = ~groups["training_hard"].cuda()
        cfg["refinement"]["neighborhood"] = dict(stages=["block2", "preclassifier"],
            coefficient=neighborhood, temperature=.07, reference_max_oof_misses=1,
            detached_bank=True, exclude_self=True, reference_size=int(reliable.sum()))
    if challenge:
        trunk, pool, head = model[:-4], model[-4:-2], model[-2:]
        cfg["refinement"].update(challenge=challenge, challenge_cells=1, challenge_fade_epochs=6)
    if spectrum:
        style_rng = torch.Generator(device="cuda").manual_seed(seed + 27)
        cfg["refinement"].update(spectrum=spectrum, spectrum_fraction=.5, preserve_dc=True,
                                 spectrum_seed=seed + 27, spectrum_fade_epochs=6)
    if evidence_mix:
        from evidence_mix import blend, compute_masks
        mix_rng = torch.Generator(device="cuda").manual_seed(seed + 28)
        protected = compute_masks(model, pixels, target)
        cfg["refinement"].update(evidence_mix=evidence_mix, mix_fraction=.5, mix_seed=seed + 28,
                                 protect_cells=5, mix_fade_epochs=6, mean_mask=float(protected.float().mean()))
    if geometry or boundary:
        if boundary:
            from boundary_views import mine_boundary
            geo_ids, geo_views, geo_info = mine_boundary(
                model, x, target, rivals, persistent, split["train_ids"], run, base)
        else:
            from geometry_mining import mine
            geo_ids, geo_views, geo_info = mine(model, pixels, target, split["train_ids"], run, w)
        geo_rng = torch.Generator(device="cuda").manual_seed(seed + 73)
        cfg["refinement"]["boundary" if boundary else "geometry"] = dict(geo_info, seed=seed + 73)
    if mentor_roots:
        from paired_teacher import mentors, soft_loss
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            teachers, settings, hashes = mentors(mentor_roots, info["split_sha256"])
        if any(settings[0][key] != cfg[key] for key in ("widths", "mean", "std", "tta")):
            raise ValueError("Student and teacher settings differ")
        cfg["refinement"].update(teacher_hashes=hashes, temperature=2., teacher_weight=.4,
                                 correct_only=True, teacher_view="same augmented training input")
    if rotation:
        from orientation import auxiliary_batch_stats, rotation_batch, rotation_scores
        orientation_trunk = model[:4]
        cfg["refinement"].update(rotation_weight=rotation, rotation_source_fraction=1/16,
                                 rotation_views=4, rotation_stage=2, rotation_group_width=64)
    folder.mkdir()
    if dual_selection:
        panel = validation_panel(run, (vx, vy), split, info)
        cfg["refinement"]["panel_sha256"] = sha256(run / "panel.json")
        alternate = run / "hard_first"
        alt_folder = alternate / "96-small"
        alt_folder.mkdir(parents=True)
        write_json(alternate / "split.json", split)
        write_json(alt_folder / "config.json", cfg)
        alt_best = None
    write_json(folder / "config.json", cfg)
    step, best = 0, None
    curve = []
    # Compare eligible snapshots only on the grouped development set. Official/test images are never loaded here.
    eval_model, _ = load_series(RECENT[initial], "96-small", info["split_sha256"])
    review = torch.stack(list(groups.values())).any(0)
    for epoch in range(1, epochs + 1):
        model.train()
        if fresh:
            model[0].bias.requires_grad_(epoch <= 3)
        batches = torch.randperm(len(y), device="cuda").split(batch)
        if related:
            assignments = torch.randperm(len(pairs), device="cuda").tensor_split(len(batches))
        if geometry or boundary:
            extra_batches = torch.randperm(len(geo_ids), device="cuda", generator=geo_rng).tensor_split(len(batches))
        if mentor_roots:
            support = torch.zeros(3, dtype=torch.long, device="cuda")
        if rotation:
            orientation_totals = torch.zeros(2, dtype=torch.long, device="cuda")
        for batch_i, idx in enumerate(batches):
            rate = learning_rate(step, steps, peak)
            if fresh:
                rate *= min(1., .2 + .8 * step / (5 * math.ceil(len(y) / batch)))
            for group in optimizer.param_groups:
                group["lr"] = rate * group["rate"]
            # Keep context on borderline examples instead of hiding the object with Cutout.
            source = pixels[idx]
            if rotation:
                # A balanced set of four views from the same shuffled source images.
                # Rotate before any asymmetric padding/cutout can reveal the answer.
                rotated, angles = rotation_batch(source[:max(1, len(idx) // 16)])
            if evidence_mix and epoch < epochs:
                n = len(idx) // 2
                donors = torch.randint(len(y), (n,), device="cuda", generator=mix_rng)
                intensity = evidence_mix * min(1., (epochs - epoch) / 6.)
                source[-n:] = blend(source[-n:], pixels[donors], protected[idx[-n:]], intensity)
            if spectrum and epoch < epochs:
                # Use the opposite half to the geometric/color augmentation. A separate
                # generator keeps all the other random draws paired with the B run.
                n = len(idx) // 2
                strength = spectrum * min(1., (epochs - epoch) / 6.)
                alpha = torch.rand((n, 1, 1, 1), device="cuda", generator=style_rng) * strength
                donors = torch.randint(len(y), (n,), device="cuda", generator=style_rng)
                source[-n:] = mix_amplitude(source[-n:], pixels[donors], alpha)
            inputs = augment_batch(source, cutout=12 if fresh else 8, translate=4 if fresh else 3)
            clean = pixels[idx] if epoch % 2 else pixels[idx].flip(-1)
            inputs = torch.where(fragile[idx, None, None, None], clean, inputs)
            if invariance:
                severity = .85 * min(1., (epochs - epoch) / 6.)
                n = len(idx) // 2
                inputs[:n] = augment_view(inputs[:n], severity=severity)
                if fresh and epoch <= epochs - 6:
                    inputs[n:] = random_style(inputs[n:], mean, std)
            batch_weights = w[idx]
            if geometry or boundary:
                extra = extra_batches[batch_i]
                added = geo_views[extra]
                inputs = torch.cat((inputs, added if epoch % 2 else added.flip(-1)))
                idx = torch.cat((idx, geo_ids[extra]))
                batch_weights = torch.cat((batch_weights, batch_weights.new_ones(len(extra))))
            if related:
                extra_idx = pairs[assignments[batch_i]].flatten()
                extra_views = augment_batch(pixels[extra_idx], cutout=0, translate=2)
                inputs = torch.cat((inputs, extra_views))
                idx = torch.cat((idx, extra_idx))
                batch_weights = torch.cat((batch_weights, extra_w[extra_idx]))

            if mentor_roots:
                with torch.no_grad():
                    teacher_inputs = inputs.contiguous(memory_format=torch.channels_last)
                    teacher_outputs = [teacher(teacher_inputs) for teacher in teachers]

            def backward():
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16):
                    batch_inputs = inputs.contiguous(memory_format=torch.channels_last)
                    if neighborhood:
                        middle = early(batch_inputs)
                        features = late(middle)
                        logits = head(features)
                    elif challenge:
                        maps = trunk(batch_inputs)
                        features = pool(maps)
                        logits = head(features)
                    elif supcon or related:
                        features = extractor(batch_inputs)
                        logits = head(features)
                    else:
                        logits = model(batch_inputs)
                    if debias:
                        ce = debiased_loss(logits, target[idx], prior[idx], debias)
                    else:
                        ce = F.cross_entropy(logits, target[idx], reduction="none", label_smoothing=.12)
                    if challenge and epoch < epochs:
                        muted, active = spatial_challenge(maps, head[0].weight, target[idx], logits)
                        masked_ce = F.cross_entropy(head(muted), target[idx], reduction="none", label_smoothing=.12)
                        alpha = challenge * min(1., (epochs - epoch) / 6.)
                        ce = ce + alpha * active * (masked_ce - ce)
                    if invariance:
                        ce = ce + .2 * contrast_rival(logits, target[idx], rivals[idx], persistent[idx])
                    if supcon:
                        ce = ce + supcon * class_contrast(features, target[idx])
                    if neighborhood:
                        mids = torch.cat((middle.float().mean((2, 3)), .25 * middle.amax((2, 3)).float()), 1)
                        early_loss = neighbor_loss(mids, target[idx], reliable[idx])
                        late_loss = neighbor_loss(features, target[idx], reliable[idx])
                        ce = ce + .5 * neighborhood * (early_loss + late_loss)
                    if distill:
                        ce = ce + distill * non_target_kl(logits, target[idx], teacher[idx], metadata["temperature"])
                    if mentor_roots:
                        divergence, count = soft_loss(logits, teacher_outputs, target[idx])
                        support.add_(torch.stack([(count == k).sum() for k in range(3)]))
                        ce = ce + .4 * divergence
                    factor = min(1., epoch / 10) if fresh else 1.
                    loss = (ce * (1 + factor * (batch_weights - 1))).mean()
                    if related:
                        loss = loss + .15 * relative_loss(features[-len(extra_idx):])
                    if rotation:
                        with auxiliary_batch_stats(orientation_trunk):
                            angle_scores = rotation_scores(orientation_trunk(rotated))
                        loss = loss + rotation * F.cross_entropy(angle_scores, angles)
                        orientation_totals[0] += (angle_scores.detach().argmax(1) == angles).sum()
                        orientation_totals[1] += len(angles)
                scaler.scale(loss).backward()

            backward()
            if sam:
                with sharpness_step(model, sam):
                    backward()
            scaler.step(optimizer)
            scaler.update()
            step += 1
        if fresh and epoch < epochs - 12 and epoch % 5 != 0:
            continue
        eval_model.load_state_dict(model.state_dict())
        correct = predict_logits(eval_model, x[review], cfg).argmax(1) == y[review]
        measures = {k: metric(correct[m[review]]) for k, m in groups.items()}
        dev_correct = predict_logits(eval_model, vx, cfg).argmax(1) == vy
        val = metric(dev_correct)
        eligible = all(m["meets_95"] for m in measures.values())
        score = selection_key(eligible, val["correct"], measures["training_hard"]["correct"])
        if best is None or score > best:
            best = score
            torch.save(dict(model=eval_model.state_dict(), config=cfg, epoch=epoch), folder / "final.pt")
        point = dict(epoch=epoch, validation=val, eligible=eligible, **measures)
        if mentor_roots:
            point["mentor_correct_counts_0_1_2"] = support.tolist()
        if rotation:
            hits, views = orientation_totals.tolist()
            point["rotation_training"] = dict(correct=hits, total=views, accuracy=hits/views)
        if dual_selection:
            point["development_hard"] = metric(dev_correct[panel])
            alt_score = selection_key(eligible, val["correct"], measures["training_hard"]["correct"],
                                      point["development_hard"]["correct"])
            if alt_best is None or alt_score > alt_best:
                alt_best = alt_score
                torch.save(dict(model=eval_model.state_dict(), config=cfg, epoch=epoch), alt_folder / "final.pt")
        curve.append(point)
        write_json(run / "curve.json", curve)
        print(epoch, "val", val["correct"], {k: m["correct"] for k, m in measures.items()}, flush=True)
    if dual_selection:
        locks = {name: sha256(path / "96-small/final.pt")
                 for name, path in (("overall_first", run), ("hard_first", alternate))}
        write_json(run / "lock.json", dict(checkpoints=locks, curve_sha256=sha256(run / "curve.json"),
                                          panel_sha256=sha256(run / "panel.json")))
        score_training(alternate, eval_model, x, y, cfg, groups, pixels, rows, review, curve)
    score_training(run, eval_model, x, y, cfg, groups, pixels, rows, review, curve)


def score_training(run, eval_model, x, y, cfg, groups, pixels, rows, review, curve):
    folder = run / "96-small"
    checkpoint = torch.load(folder / "final.pt", map_location="cpu", weights_only=True)
    eval_model.load_state_dict(checkpoint["model"])
    preds = predict_logits(eval_model, x, cfg).argmax(1)
    hits = preds == y
    all_scores = {"train": metric(hits), **{k: metric(hits[m]) for k, m in groups.items()}}
    hard = groups["training_hard"]
    torch.manual_seed(973)
    crop_hits = []
    with torch.inference_mode():
        for _ in range(6):
            guessed = torch.cat([eval_model(augment_batch(b, cutout=0, translate=4)).argmax(1)
                                 for b in pixels.split(1024)]).cpu()
            crop_hits.append((guessed == y)[hard])
    all_scores["hard_crop_views"] = metric(torch.cat(crop_hits))
    with (run / "train_review.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[*rows[0], "new_prediction", "new_correct"])
        writer.writeheader()
        for i in review.nonzero().flatten().tolist():
            writer.writerow(dict(rows[i], new_prediction=int(preds[i]), new_correct=int(hits[i])))
    selected = next(row for row in curve if row["epoch"] == checkpoint["epoch"])
    result = dict(checkpoint_sha256=sha256(folder / "final.pt"), epoch=checkpoint["epoch"],
                  validation=selected["validation"], **all_scores)
    if "development_hard" in selected:
        result["development_hard"] = selected["development_hard"]
    write_json(run / "training_scores.json", result)
    print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--initial", choices=tuple(RECENT), default="control")
    parser.add_argument("--peak", type=float, default=.025)
    parser.add_argument("--seed", type=int, default=3077)
    parser.add_argument("--invariance", action="store_true")
    parser.add_argument("--fresh", action="store_true", help="Reset all weights and add random photometric views")
    parser.add_argument("--sam", type=float, default=0., help="SAM L2 radius, zero for regular SGD")
    parser.add_argument("--supcon", type=float, default=0., help="Extra supervised contrastive loss coefficient")
    parser.add_argument("--related", action="store_true", help="Replay fitting-only neighbor groups")
    parser.add_argument("--distill", type=float, default=0., help="Weight for out-of-fold non-target KL")
    parser.add_argument("--challenge", type=float, default=0., help="Fraction of CE with the dominant spatial cell masked")
    parser.add_argument("--spectrum", type=float, default=0., help="Upper limit on non-DC amplitude mixing")
    parser.add_argument("--evidence-mix", type=float, default=0., help="Replace low-evidence cells with blurred donor pixels")
    parser.add_argument("--dual-selection", action="store_true", help="Lock both validation selectors from one run")
    parser.add_argument("--geometry", action="store_true", help="Replay one parent-mined difficult view per selected image")
    parser.add_argument("--boundary", action="store_true", help="Replay label-preserving two-level training perturbations")
    parser.add_argument("--mentors", type=Path, nargs=2, help="Two frozen same-split teachers for augmented-view KL")
    parser.add_argument("--rotation", type=float, default=0., help="Training-only quarter-turn loss weight")
    parser.add_argument("--debias", type=float, default=0., help="Weight of the fixed OOF prior in training only")
    parser.add_argument("--neighborhood", type=float, default=0., help="Block-2 and final soft neighbor supervision")
    args = parser.parse_args()
    if not math.isfinite(args.neighborhood) or args.neighborhood < 0:
        parser.error("Expected finite nonnegative --neighborhood")
    if not math.isfinite(args.supcon) or args.supcon < 0:
        parser.error("Expected a finite nonnegative --supcon")
    if args.related and args.fresh:
        parser.error("Related-image mining requires a fitted training-only reference")
    if args.geometry and (args.related or args.fresh):
        parser.error("Geometry mining requires a fitted parent and its own replay stream")
    if args.boundary and (args.geometry or args.related or args.fresh or args.mentors):
        parser.error("Boundary replay needs the fitted parent and a separate replay stream")
    if args.mentors and (args.sam or args.distill or args.related or args.geometry or args.fresh):
        parser.error("--mentors needs one pass over the 45k training draw, without another teacher loss")
    if not math.isfinite(args.rotation) or args.rotation < 0 or (args.rotation and args.sam):
        parser.error("Expected a nonnegative finite rotation loss and one gradient pass")
    if not 0 <= args.debias <= 1 or (args.debias and (args.distill or args.mentors or args.challenge)):
        parser.error("--debias expects a value in [0, 1] and no other logit mixing")
    if not math.isfinite(args.distill) or args.distill < 0:
        parser.error("Expected finite nonnegative --distill")
    if not 0 <= args.challenge <= 1:
        parser.error("Expected --challenge between 0 and 1")
    if not 0 <= args.spectrum <= 1:
        parser.error("Expected --spectrum between 0 and 1")
    if not 0 <= args.evidence_mix <= 1 or (args.evidence_mix and (args.fresh or args.spectrum)):
        parser.error("--evidence-mix needs a value in [0,1], a fitted parent and no simultaneous spectrum mixing")
    train(args.run, args.epochs, args.initial, args.peak, args.seed, invariance=args.invariance or args.fresh,
          fresh=args.fresh, sam=args.sam, supcon=args.supcon, related=args.related, distill=args.distill,
          challenge=args.challenge, spectrum=args.spectrum, evidence_mix=args.evidence_mix,
          dual_selection=args.dual_selection, geometry=args.geometry, mentor_roots=args.mentors,
          boundary=args.boundary, rotation=args.rotation, debias=args.debias, neighborhood=args.neighborhood)
