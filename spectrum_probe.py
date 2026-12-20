"""Post-fit mechanism check using matched within-class vs other-class donors on grouped validation."""

import argparse
from pathlib import Path

import torch

from audit_generalization import load_series
from compare_accuracy import write_report
from mine_recent import OOF, read_source
from refine_hard import mix_amplitude
from score_airbench import accuracy
from train_accuracy import read_json, sha256


def donor_pairs(y, target, seed):
    """For each query, pair an in-class and a random different-class training image."""
    gen = torch.Generator().manual_seed(seed)
    bank = torch.stack([torch.where(y == i)[0] for i in range(10)])
    other = (target + torch.randint(1, 10, target.shape, generator=gen)) % 10
    positions = torch.randint(bank.size(1), (2, len(target)), generator=gen)
    return bank[target, positions[0]], bank[other, positions[1]]


@torch.inference_mode()
def probe(root, training, development, pairs):
    from train_airbench import normalized

    digest = sha256(OOF / "split.json")
    info = read_json(root / "training_scores.json")
    if sha256(root / "split.json") != digest or sha256(root / "96-small/final.pt") != info["checkpoint_sha256"]:
        raise ValueError("Expected a locked model using the original grouped split")
    model, cfg = load_series(root, "96-small", digest)
    train_x, train_y = training
    val_x, y = development
    x = normalized(val_x, cfg["mean"], cfg["std"])
    bank = normalized(train_x, cfg["mean"], cfg["std"])

    def predict(images):
        return torch.cat([model(b.contiguous(memory_format=torch.channels_last)).float().cpu()
                          for b in images.split(512)])

    clean = predict(x)
    result = {"checkpoint_sha256": info["checkpoint_sha256"], "clean": accuracy(clean.argmax(1) == y)}
    for strength in (.2, .4):
        matching, different, transfer, shift = [], [], [], []
        for positive, negative in pairs:
            same = predict(mix_amplitude(x, bank[positive], strength))
            other = predict(mix_amplitude(x, bank[negative], strength))
            rival = train_y[negative]
            matching.append(same.argmax(1) == y)
            different.append(other.argmax(1) == y)
            transfer.append((other.argmax(1) == rival).int() - (clean.argmax(1) == rival).int())
            # Change in donor vs true-class margin under different rather than matching style.
            change = other - same
            shift.append((change.gather(1, rival[:, None]) - change.gather(1, y[:, None])).flatten())
        delta = torch.stack(matching).float().mean(0) - torch.stack(different).float().mean(0)
        result[str(strength)] = {
            "same_class": accuracy(torch.cat(matching)), "different_class": accuracy(torch.cat(different)),
            "gap_pp": 100 * delta.mean().item(), "net_extra_donor_predictions": int(torch.cat(transfer).sum()),
            "donor_vs_true_margin_change": torch.cat(shift).mean().item(),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--trial", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(8)
    training, dev, _, _ = read_source()
    seeds = [113, 251, 379, 503]
    pairs = [donor_pairs(training[1], dev[1], seed) for seed in seeds]
    results = {"scope": "single-view validation diagnostics, matched donor indices, no selection",
               "donor_seeds": seeds, "validation_images": len(dev[1])}
    for name, path in (("base", args.base), ("trial", args.trial)):
        results[name] = probe(path, training, dev, pairs)
        print(name, results[name], flush=True)
    write_report(args.trial / "spectrum_probe.json", results)
