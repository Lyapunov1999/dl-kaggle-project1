"""Predict test_images with a trained residual model and write a Kaggle CSV."""

import argparse
import csv
import hashlib
import json
import math
import re
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.torch_version import TorchVersion
from torchvision.transforms.functional import pil_to_tensor

from data import CLASS_NAMES, MEAN, STD, make_eval_transform
from model import SmallResNet


IMAGE_NAME = re.compile(r"test_(\d+)\.png$", re.IGNORECASE)


class TestImages(Dataset):
    def __init__(self, directory, transform=None):
        paths = list(Path(directory).glob("test_*.png"))
        if not paths or any(IMAGE_NAME.fullmatch(path.name) is None for path in paths):
            raise ValueError(f"No valid test_XXXX.png images found in {directory}")
        self.paths = sorted(paths, key=lambda path: int(IMAGE_NAME.fullmatch(path.name).group(1)))
        self.ids = [int(IMAGE_NAME.fullmatch(path.name).group(1)) for path in self.paths]
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Duplicate image IDs found")
        self.transform = make_eval_transform() if transform is None else transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB"))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    weights = parser.add_mutually_exclusive_group(required=True)
    weights.add_argument("--checkpoint", type=Path, help="Model checkpoint (use --run-dir for locked training runs)")
    weights.add_argument("--run-dir", type=Path, help="Completed accuracy or DeepAvgResNet run directory")
    parser.add_argument("--images", type=Path, default=Path("test_images"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sample-submission", type=Path, default=Path("sample_submission.csv"),
                        help="Template defining the exact test IDs and their output order")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--label-format", choices=("index", "name"), default="index",
                        help="Use CIFAR-10 class indices (0-9) or class names")
    parser.add_argument("--id-column", default="id")
    parser.add_argument("--label-column", default="label")
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch-size must be positive and workers cannot be negative")
    if not args.id_column or not args.label_column or args.id_column == args.label_column:
        parser.error("id-column and label-column must be distinct, nonempty names")
    if args.run_dir is not None:
        accuracy_checkpoint = args.run_dir / "best.pt"
        if accuracy_checkpoint.exists() or (args.run_dir / "selection.json").exists():
            args.checkpoint = accuracy_checkpoint
            if args.output is None:
                args.output = args.run_dir / "submission.csv"
        else:
            args.checkpoint = args.run_dir / "best_deep_avg.pt"
            if args.output is None:
                args.output = Path("submission_deep_avg.csv")
    return args


def read_template(path, id_column="id", label_column="label"):
    """Keep the template's row order and literal IDs while checking numeric identity."""
    with Path(path).open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if (not reader.fieldnames or len(reader.fieldnames) != 2
                or set(reader.fieldnames) != {id_column, label_column}):
            raise ValueError(f"Template must contain exactly {id_column},{label_column} columns: {path}")
        columns = reader.fieldnames
        rows, seen = [], set()
        for line_number, row in enumerate(reader, start=2):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed template row {line_number}: {path}")
            try:
                image_id = int(row[id_column])
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid template image ID at row {line_number}: {row[id_column]!r}") from error
            if image_id < 0 or image_id in seen:
                raise ValueError(f"Negative or duplicate template image ID: {image_id}")
            seen.add(image_id)
            rows.append((image_id, row[id_column]))
    if not rows:
        raise ValueError(f"Template has no image IDs: {path}")
    return columns, rows


def validate_image_ids(images, template_rows):
    image_ids = set(images.ids)
    template_ids = {image_id for image_id, _ in template_rows}
    missing, extra = template_ids - image_ids, image_ids - template_ids
    if missing or extra:
        raise ValueError(
            f"Template/image ID mismatch; missing images: {sorted(missing)[:10]}; "
            f"extra images: {sorted(extra)[:10]}"
        )


def checkpoint_normalization(checkpoint):
    data_config = checkpoint.get("config", {}).get("data", {})
    mean, std = data_config.get("mean", MEAN), data_config.get("std", STD)
    try:
        mean, std = tuple(float(value) for value in mean), tuple(float(value) for value in std)
    except (TypeError, ValueError) as error:
        raise ValueError("Checkpoint mean/std must contain three finite numbers") from error
    if (len(mean) != 3 or len(std) != 3 or not all(math.isfinite(value) for value in mean + std)
            or any(value <= 0 for value in std)):
        raise ValueError("Checkpoint mean/std must contain three finite numbers and std must be positive")
    return mean, std


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_output_paths(output, metadata_path, protected_paths):
    for destination in (output, metadata_path):
        resolved = destination.resolve()
        for source in protected_paths:
            if resolved == source.resolve() or (
                    destination.exists() and source.exists() and destination.samefile(source)):
                raise ValueError(f"Output would overwrite an input file: {destination} -> {source}")


def read_deep_run(run_dir, checkpoint_path):
    """Recover normalization and provenance from the run that selected the weights."""
    config_path, summary_path = run_dir / "config.json", run_dir / "summary.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if config.get("model_name", "DeepAvgResNet") != "DeepAvgResNet":
        raise ValueError(f"Not a DeepAvgResNet run: {run_dir}")
    if summary["checkpoint_sha256"] != file_sha256(checkpoint_path):
        raise ValueError(f"DeepAvgResNet checkpoint hash mismatch: {checkpoint_path}")

    protected_paths = [config_path, summary_path]
    if "mean" not in config or "std" not in config:
        # The first local four-stage experiment recorded normalization in its reference run.
        base_path = Path(config["base_run"]) / "config.json"
        base = json.loads(base_path.read_text(encoding="utf-8"))
        config = {**base, **config}
        protected_paths.append(base_path)
    if config.get("tta") not in (0, 1, 2):
        raise ValueError("DeepAvgResNet config must specify a valid TTA level (0, 1 or 2)")
    config["model_name"] = "DeepAvgResNet"
    config["data"] = {"mean": config["mean"], "std": config["std"]}
    selected = summary["best"]
    return config, selected["epoch"], selected["clean"]["accuracy"], protected_paths


def read_accuracy_run(run_dir):
    """Recover the locked checkpoint and inference settings from an accuracy run."""
    from train_accuracy import read_selection

    config_path, selection_path = run_dir / "config.json", run_dir / "selection.json"
    selection = read_selection(run_dir)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    epoch = selection.get("epoch")
    validation = selection.get("validation")
    validation_accuracy = validation.get("accuracy") if isinstance(validation, dict) else None
    if type(epoch) is not int or epoch < 1:
        raise ValueError(f"Accuracy run selection must specify a positive epoch: {selection_path}")
    if type(validation_accuracy) not in (int, float) or not 0 <= validation_accuracy <= 1:
        raise ValueError(f"Accuracy run selection must specify validation accuracy between 0 and 1: {selection_path}")
    if "mean" not in config or "std" not in config:
        raise ValueError(f"Accuracy run is missing training normalization: {config_path}")

    config.setdefault("model_name", config.get("model", {}).get("name", "FastCifarResNet"))
    if config["model_name"] == "FastCifarResNet":
        config.setdefault("pooling", "floor")
    config["data"] = {**config.get("data", {}), "mean": config["mean"], "std": config["std"]}
    return config, epoch, validation_accuracy, [config_path, selection_path]


def cifar_pixels(image):
    if image.size != (32, 32):
        raise ValueError(f"Expected a 32x32 CIFAR test image, got {image.size}")
    return pil_to_tensor(image)


def main(argv=None):
    args = parse_args(argv)
    columns, template_rows = read_template(args.sample_submission, args.id_column, args.label_column)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    protected_paths = []
    run_config = None
    if args.run_dir is not None:
        if args.checkpoint.name == "best.pt":
            run_info = read_accuracy_run(args.run_dir)
        else:
            run_info = read_deep_run(args.run_dir, args.checkpoint)
        run_config, selected_epoch, validation_accuracy, protected_paths = run_info
    # train.py records torch.__version__ in the checkpoint config.
    with torch.serialization.safe_globals([TorchVersion]):
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    checkpoint_directory = args.checkpoint.parent
    if (run_config is None and not checkpoint.get("config") and args.checkpoint.name == "best.pt"
            and (checkpoint_directory / "selection.json").is_file()):
        run_config, selected_epoch, validation_accuracy, protected_paths = read_accuracy_run(checkpoint_directory)
        if args.output is None:
            args.output = checkpoint_directory / "submission.csv"
    if run_config is not None:
        if checkpoint.get("epoch") != selected_epoch:
            raise ValueError(f"Checkpoint epoch does not match the selected epoch: {args.checkpoint}")
        checkpoint["config"] = run_config
        checkpoint["val_acc"] = validation_accuracy
    config = checkpoint.get("config", {})
    model_config = config.get("model", {})
    model_name = config.get("model_name", model_config.get("name", "SmallResNet"))
    if model_name not in ("SmallResNet", "DeepAvgResNet", "FastCifarResNet", "MultiScaleCifarResNet"):
        raise ValueError(f"Unsupported checkpoint model: {model_name!r}")
    if args.output is None:
        # A benchmark experiment should not replace the existing repository submission.
        args.output = (args.checkpoint.parent / "submission.csv" if model_name == "MultiScaleCifarResNet"
                       else Path("submission.csv"))
    data_config = config.get("data", {})
    if model_name == "MultiScaleCifarResNet" and ("mean" not in data_config or "std" not in data_config):
        raise ValueError("MultiScaleCifarResNet checkpoint is missing training normalization")
    use_training_preprocessing = model_name != "SmallResNet"
    mean, std = checkpoint_normalization(checkpoint)
    transform = cifar_pixels if use_training_preprocessing else make_eval_transform(mean=mean, std=std)
    images = TestImages(args.images, transform=transform)
    validate_image_ids(images, template_rows)
    metadata_path = args.output.with_name(args.output.name + ".metadata.json")
    protected_paths.extend([args.checkpoint, args.sample_submission, Path.cwd() / "train_labels.csv", *images.paths])
    recorded_labels = config.get("labels")
    if recorded_labels:
        protected_paths.append(Path(recorded_labels))
    validate_output_paths(args.output, metadata_path, protected_paths)
    class_names = data_config.get("class_names", CLASS_NAMES)
    if (not isinstance(class_names, (list, tuple)) or len(class_names) != 10
            or any(not isinstance(name, str) for name in class_names) or len(set(class_names)) != 10):
        raise ValueError("Checkpoint class_names must contain ten unique class names")
    print(f"Checkpoint: {args.checkpoint.resolve()} | epoch: {checkpoint.get('epoch', 'unknown')} | "
          f"saved validation accuracy: {checkpoint.get('val_acc', 'unknown')}")
    if use_training_preprocessing:
        from fast_cifar import evaluation_logits
        from train_accuracy import inference_context, normalize

        tta = config.get("tta")
        if type(tta) is not int or tta not in (0, 1, 2):
            raise ValueError(f"{model_name} config must specify a valid TTA level (0, 1 or 2)")
        if model_name == "FastCifarResNet":
            from train_accuracy import build_model

            model, _ = build_model(config["widths"], device, pooling=config.get("pooling", "floor"))
            parameters = config["parameters"]
        elif model_name == "MultiScaleCifarResNet":
            from benchmark_model import MultiScaleCifarResNet

            model = MultiScaleCifarResNet(widths=model_config["widths"], blocks=model_config["blocks"])
            parameters = model_config["parameters"]
        else:
            from deep_avg_model import DeepAvgResNet

            model = DeepAvgResNet()
            parameters = config["parameters"]
        if sum(p.numel() for p in model.parameters()) != parameters:
            raise ValueError(f"{model_name} model does not match the recorded parameter count")
        model = model.to(device=device, memory_format=torch.channels_last)

        def infer(batch):
            pixels = normalize(batch, device, mean, std)
            with inference_context(device):
                return evaluation_logits(model, pixels, tta=tta)
    else:
        # Checkpoints predating architecture metadata use the original smaller model.
        model = SmallResNet(widths=model_config.get("widths", (32, 64, 128, 256)),
                            blocks=model_config.get("blocks", (2, 2, 2, 2))).to(device)

        def infer(batch):
            return model(batch.to(device, non_blocking=True))

    model.load_state_dict(checkpoint["model"])
    model.eval()
    loader = DataLoader(images, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        pin_memory=device.type == "cuda")

    predictions = []
    with torch.inference_mode():
        for batch in loader:
            labels = infer(batch).argmax(dim=1).cpu().tolist()
            predictions.extend(labels)

    predictions_by_id = dict(zip(images.ids, predictions, strict=True))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for image_id, original_id in template_rows:
            label = predictions_by_id[image_id]
            writer.writerow({args.id_column: original_id,
                             args.label_column: class_names[label] if args.label_format == "name" else label})
    metadata = {
        "checkpoint": {
            "path": str(args.checkpoint.resolve()), "sha256": file_sha256(args.checkpoint),
            "epoch": checkpoint.get("epoch"), "val_acc": checkpoint.get("val_acc"),
            "config": config,
        },
        "submission": {"path": str(args.output.resolve()), "sha256": file_sha256(args.output)},
        "sample_submission": {"path": str(args.sample_submission.resolve()),
                              "sha256": file_sha256(args.sample_submission)},
        "images": str(args.images.resolve()),
        "normalization": {"mean": mean, "std": std},
        "class_names": class_names, "prediction_count": len(predictions),
        "label_format": args.label_format, "id_column": args.id_column, "label_column": args.label_column,
    }
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)
        file.write("\n")
    print(f"Wrote {len(predictions)} predictions to {args.output} using {args.checkpoint} on {device}")
    print(f"Prediction metadata: {metadata_path}")


if __name__ == "__main__":
    main()
