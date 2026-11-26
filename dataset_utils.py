import json
from pathlib import Path
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset


DEFAULT_DATASET_ROOT = Path("dataset/Plant_leave_diseases_dataset_with_augmentation")
DEFAULT_SPLIT_FILE = Path("dataset_splits_portable.json")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def resolve_image_path(raw_path, dataset_root=DEFAULT_DATASET_ROOT):
    """Resolve portable or legacy absolute split paths against the workspace dataset."""
    candidate = Path(raw_path)
    if candidate.is_file():
        return str(candidate)

    portable_candidate = dataset_root / candidate
    if portable_candidate.is_file():
        return str(portable_candidate)

    # Fallback for legacy Windows absolute paths stored in older JSON split files.
    parts = raw_path.replace("\\", "/").split("/")
    if len(parts) >= 2:
        tail_candidate = dataset_root / parts[-2] / parts[-1]
        if tail_candidate.is_file():
            return str(tail_candidate)

    return str(portable_candidate)


def load_split_data(split_file=DEFAULT_SPLIT_FILE, dataset_root=DEFAULT_DATASET_ROOT):
    """Load dataset splits and resolve all image paths relative to dataset_root."""
    split_file = Path(split_file)
    dataset_root = Path(dataset_root)

    if not split_file.exists():
        raise FileNotFoundError(f"Dataset split file not found: {split_file}")

    with split_file.open("r", encoding="utf-8") as file:
        split_data = json.load(file)

    required_keys = [
        "class_names",
        "train_paths",
        "train_labels",
        "val_paths",
        "val_labels",
        "test_paths",
        "test_labels",
    ]
    for key in required_keys:
        if key not in split_data:
            raise KeyError(f"Required key '{key}' is missing from {split_file}.")

    class_names = split_data["class_names"]
    num_classes = len(class_names)
    if num_classes == 0:
        raise ValueError("No classes found in dataset split.")

    for split_name in ("train", "val", "test"):
        raw_paths = split_data[f"{split_name}_paths"]
        labels = split_data[f"{split_name}_labels"]
        if len(raw_paths) != len(labels):
            raise ValueError(f"{split_name}: paths and labels lengths do not match.")
        if not raw_paths:
            raise ValueError(f"{split_name} split contains no images.")
        if any(not isinstance(lbl, int) or lbl < 0 or lbl >= num_classes for lbl in labels):
            raise ValueError(f"Invalid label found in {split_name} split.")

        resolved_paths = [resolve_image_path(p, dataset_root) for p in raw_paths]
        missing = [p for p in resolved_paths if not Path(p).is_file()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} images missing from {split_name} split. Example: {missing[0]}"
            )
        split_data[f"{split_name}_paths"] = resolved_paths

    return split_data


class PlantDataset(Dataset):
    """PyTorch Dataset supporting class-aware transforms (e.g., skipping bg swap on background class)."""

    def __init__(
        self,
        image_paths,
        labels,
        transform=None,
        background_transform=None,
        background_label_idx=None,
    ):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.background_transform = background_transform
        self.background_label_idx = background_label_idx

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        label = self.labels[index]

        try:
            with Image.open(image_path) as img:
                image = img.convert("RGB")
        except (OSError, UnidentifiedImageError) as error:
            raise RuntimeError(f"Could not read image: {image_path}") from error

        if (
            self.background_transform is not None
            and self.background_label_idx is not None
            and label == self.background_label_idx
        ):
            image = self.background_transform(image)
        elif self.transform is not None:
            image = self.transform(image)

        return image, label
