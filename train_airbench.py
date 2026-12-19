"""Train the published Airbench networks on the course split (CUDA only).

Uses Keller Jordan's MIT-licensed cifar10-airbench, pinned in README.md.
Only the input data, validation set and (for 96-small) widths are replaced.
"""

import argparse
import csv
import math
from pathlib import Path
from unittest.mock import patch

import torch
from torchvision.transforms import Normalize

from accuracy_data import load_data
from experiment import make_run_dir, write_json
from train_accuracy import sha256, training_normalization

if not (Path(__file__).parent / "outputs/airbench_reference/airbench/utils.py").is_file():
    raise ImportError("Clone the pinned Airbench code into outputs/airbench_reference as shown in README.md")

from outputs.airbench_reference.airbench import (
    lib_airbench94, lib_airbench95, lib_airbench96, utils,
)


RECIPES = {"94": lib_airbench94, "95": lib_airbench95, "96": lib_airbench96,
           "96-small": lib_airbench96}
VARIANTS = tuple(RECIPES)
SMALL_WIDTHS = dict(block1=128, block2=256, block3=352)


def build_net(variant):
    if variant == "96-small":
        with patch.dict(lib_airbench96.hyp["net"], widths=SMALL_WIDTHS):
            return lib_airbench96.make_net96()
    return getattr(RECIPES[variant], f"make_net{variant}")()


def normalized(images, mean, std):
    pixels = images.to("cuda", dtype=torch.float16, memory_format=torch.channels_last) / 255
    return Normalize(mean, std)(pixels)


class CourseLoader(utils.CifarLoader):
    """Reuse the upstream GPU augmentations without its CIFAR download or test labels."""

    def __init__(self, pair, mean, std, batch_size, aug=None):
        self.epoch = 0
        self.images = pair[0].to("cuda", dtype=torch.float16, memory_format=torch.channels_last) / 255
        self.labels = pair[1].cuda()
        self.normalize = Normalize(mean, std)
        self.proc_images = {}
        self.batch_size = batch_size
        self.aug = aug or {}
        self.shuffle = self.drop_last = self.altflip = bool(aug)


def fit(run, variant, training, validation, mean, std, seed, *, regmixup=False):
    torch.manual_seed(seed)
    hyp = RECIPES[variant].hyp
    opt = hyp["opt"]
    loader = CourseLoader(training, mean, std, opt["batch_size"], hyp["aug"])
    dev = CourseLoader(validation, mean, std, 2000)
    model = build_net(variant)
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if variant == "96-small" and params > 5_000_000:
        raise ValueError("Course model is too large")
    # The legacy paper script uses a shorter warmup and decays to zero for 96.
    peak, end = (0.1, 0.0) if variant.startswith("96") else (0.23, 0.07)
    config = dict(variant=variant, seed=seed, parameters=params, trainable=trainable,
                  split_sha256=sha256(run / "split.json"),
                  widths=SMALL_WIDTHS if variant == "96-small" else hyp["net"]["widths"],
                  mean=mean, std=std, opt=opt, aug=hyp["aug"], altflip=True, tta=2,
                  lr_peak=peak, lr_end=end, steps=math.ceil(len(loader) * opt["train_epochs"]),
                  torch_version=str(torch.__version__), device=torch.cuda.get_device_name())
    folder = run / variant
    folder.mkdir()
    if regmixup:
        config.update(regmixup_alpha=20., original_loss_weight=.5, forward_batch_size=2 * loader.batch_size)
    write_json(folder / "config.json", config)
    print(f"Airbench {variant}: {params:,} parameters, {trainable:,} trainable", flush=True)
    with (folder / "metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "last_batch_loss", "last_batch_acc", "val_acc", "val_tta_acc", "gpu_seconds"])
        log = utils.print_training_details

        def record(values, is_final_entry):
            log(values, is_final_entry)
            epoch = "final" if is_final_entry else values["epoch"] + 1
            writer.writerow([epoch, values["train_loss"], values["train_acc"], values["val_acc"],
                             values.get("tta_val_acc"), values["total_time_seconds"]])
            file.flush()

        if regmixup:
            from regmixup import train_paired
            train_paired(model, loader, dev, config, writer, file)
        else:
            # utils.train constructs its evaluation loader internally. Never open the official test set.
            with patch.object(utils, "CifarLoader", return_value=dev), patch.object(utils, "print_training_details", record):
                utils.train(loader, opt["train_epochs"], opt["label_smoothing"], opt["lr"],
                            opt["bias_scaler"], opt["momentum"], opt["weight_decay"],
                            opt["whiten_bias_epochs"], 2, lambda: model, 0, True, lr_peak=peak, lr_end=end)
    torch.save({"model": model.state_dict(), "config": config}, folder / "final.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--regmixup", action="store_true", help="Paired clean + mixed training for --variants 96-small")
    args = parser.parse_args()
    if args.regmixup and args.variants != ["96-small"]:
        parser.error("--regmixup requires --variants 96-small")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark_limit = 3
    run = make_run_dir(Path("runs/airbench_series"))
    print(f"Run: {run}", flush=True)
    training, validation, _, split = load_data(cache_path="outputs/accuracy_pixels.pt")
    write_json(run / "split.json", split)
    mean, std = training_normalization(training[0])
    for variant in dict.fromkeys(args.variants):
        fit(run, variant, training, validation, mean, std, args.seed, regmixup=args.regmixup)


if __name__ == "__main__":
    main()
