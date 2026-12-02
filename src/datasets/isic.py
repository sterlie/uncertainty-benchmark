import os
from typing import Dict, Iterable

import numpy as np
import pandas as pd
import PIL.Image as Image
import torch
from torchvision import transforms


DEFAULT_ALL_CLASSES = ["AKIEC", "BCC", "BEN_OTH", "BKL", "DF", "INF", "MAL_OTH", "MEL", "NV", "SCCKA", "VASC"]
DEFAULT_SELECTED_CLASSES = ["BCC", "SCCKA", "AKIEC", "NV", "BKL", "MEL"]


class DownUpsample:
    """Lower the effective resolution of a CHW tensor while keeping its pixel size.

    The image is downsampled by average pooling over non-overlapping factor x factor blocks and
    upsampled back to the original height/width (*upsample_mode*), so the model sees the same
    number of pixels but less detail. factor <= 1 is a no-op.
    """

    def __init__(self, factor: int, upsample_mode: str = "bilinear"):
        self.factor = int(factor)
        self.upsample_mode = str(upsample_mode)

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        if self.factor <= 1:
            return img
        import torch.nn.functional as F

        h, w = img.shape[-2:]
        if h % self.factor or w % self.factor:
            raise ValueError(f"Image size {h}x{w} is not divisible by downsample factor {self.factor}")
        x = F.avg_pool2d(img.unsqueeze(0), kernel_size=self.factor)
        align = False if self.upsample_mode in ("bilinear", "bicubic") else None
        x = F.interpolate(x, size=(h, w), mode=self.upsample_mode, align_corners=align)
        return x.squeeze(0).clamp(0.0, 1.0)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(factor={self.factor}, upsample_mode={self.upsample_mode})"


class RandomDownUpsample:
    """Apply DownUpsample with a factor drawn uniformly at random from *factors* for every image.

    A factor of 1 leaves the image at its original resolution, so including 1 in *factors* keeps
    full-resolution images in the training mix with the same probability as every other level.
    """

    def __init__(self, factors: Iterable[int], upsample_mode: str = "bilinear"):
        self.factors = [int(f) for f in factors]
        if not self.factors:
            raise ValueError("RandomDownUpsample needs at least one factor")
        self.ops = [DownUpsample(f, upsample_mode=upsample_mode) for f in self.factors]

    def __call__(self, img: torch.Tensor) -> torch.Tensor:
        idx = int(torch.randint(len(self.ops), (1,)).item())
        return self.ops[idx](img)

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(factors={self.factors}, upsample_mode={self.ops[0].upsample_mode})"


def build_isic_val_transform(image_size: int = 224, downsample_factor: int = 1, upsample_mode: str = "bilinear"):
    tfms = [
        transforms.ToPILImage(),
        transforms.Resize(256),
        transforms.CenterCrop(int(image_size)),
        transforms.ToTensor(),
    ]
    if int(downsample_factor) > 1:
        tfms.append(DownUpsample(downsample_factor, upsample_mode=upsample_mode))
    tfms.append(transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)))
    return transforms.Compose(tfms)


def build_isic_train_transform(image_size: int = 224, downsample_factors=None, upsample_mode: str = "bilinear"):
    """downsample_factors: if given, each training image is degraded with a factor drawn uniformly
    from this list (see RandomDownUpsample), after augmentation and before normalization."""
    tfms = [
        transforms.ToPILImage(),
        transforms.RandomResizedCrop(int(image_size), scale=(0.7, 1.0)),
        transforms.RandomApply([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        ], p=0.7),
        transforms.ToTensor(),
    ]
    if downsample_factors:
        tfms.append(RandomDownUpsample(downsample_factors, upsample_mode=upsample_mode))
    tfms.append(transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)))
    return transforms.Compose(tfms)


def prepare_isic_table(
    metadata_csv: str,
    groundtruth_csv: str,
    images_dir: str,
    lesion_id_col: str = "lesion_id",
    image_id_col: str = "isic_id",
    image_type_filter: Iterable[str] = ("dermoscopic",),
    all_classes: Iterable[str] = DEFAULT_ALL_CLASSES,
    selected_classes: Iterable[str] = DEFAULT_SELECTED_CLASSES,
    nested_image_folders: bool = True,
) -> pd.DataFrame:
    """Build normalized ISIC dataframe with multiclass labels and resolved image paths."""
    if not os.path.exists(metadata_csv):
        raise FileNotFoundError(f"ISIC metadata csv not found: {metadata_csv}")
    if not os.path.exists(groundtruth_csv):
        raise FileNotFoundError(f"ISIC groundtruth csv not found: {groundtruth_csv}")

    meta = pd.read_csv(metadata_csv)
    gt = pd.read_csv(groundtruth_csv)

    if lesion_id_col not in meta.columns or lesion_id_col not in gt.columns:
        raise ValueError(
            f"lesion_id_col '{lesion_id_col}' must exist in both metadata and groundtruth"
        )

    merged = meta.merge(gt, on=lesion_id_col, how="inner")
    if len(merged) == 0:
        raise ValueError("ISIC metadata/groundtruth merge is empty. Check lesion_id values.")

    # filter data based on image_type
    if image_type_filter and "image_type" in merged.columns:
        allowed = {str(x).strip().lower() for x in image_type_filter}
        merged = merged[merged["image_type"].astype(str).str.lower().isin(allowed)].reset_index(drop=True)

    if image_id_col not in merged.columns:
        raise ValueError(f"image_id_col '{image_id_col}' not found in merged ISIC table")

    all_classes = [str(c) for c in all_classes]
    selected_classes = [str(c) for c in selected_classes]
    
    # check if all selected classes exists in meta data 
    missing = [c for c in all_classes if c not in merged.columns]
    if missing:
        raise ValueError(f"GroundTruth CSV is missing expected class columns: {missing}")
    
    # check if selected classes has i col in meta data 
    selected_present = [c for c in selected_classes if c in merged.columns]
    # if selected classes are missing in metadata reaise error
    if len(selected_present) != len(selected_classes):
        raise ValueError("Some selected_classes are not present in merged table.")
    
    # save groundtruth class label in '_class_name' row 
    # save groundtruth class label as a float32 multilabel vector
    label_matrix = merged[selected_present].values.astype("float32")
    merged["label"] = [label_matrix[i] for i in range(len(label_matrix))]
    merged["image_id"] = merged[image_id_col].astype(str)


    # handle if images are saved in a nested dir
    if nested_image_folders:
        merged["image_path"] = merged.apply(
            lambda r: os.path.join(images_dir, str(r[lesion_id_col]), f"{r['image_id']}.jpg"),
            axis=1,
        )
    else:
        merged["image_path"] = merged["image_id"].map(lambda i: os.path.join(images_dir, f"{i}.jpg"))

    return merged


def build_isic_subgroup_slices(df: pd.DataFrame, subgroup: str) -> Dict[str, pd.DataFrame]:
    """Split an ISIC dataframe into subgroup-specific slices (moving ood)"""
    if subgroup == "age":
        col = "age_approx"
        return {
            "under_30": df[df[col] <= 30],
            "35": df[df[col] == 35],
            "40": df[df[col] == 40],
            "45": df[df[col] == 45],
            "50": df[df[col] == 50],
            "55": df[df[col] == 55],
            "60": df[df[col] == 60],
            "65": df[df[col] == 65],
            "70": df[df[col] == 70],
            "75": df[df[col] == 75],
            "80": df[df[col] == 80],
            "85": df[df[col] == 85],
        }

    if subgroup == "skin_tone":
        return {f"tone_{tone}": df[df["skin_tone_class"] == tone] for tone in [1, 2, 3, 4, 5]}

    if subgroup == "hair":
        col = "MONET_hair"
        return {
            "level_1": df[df[col] < 0.2],
            "level_2": df[(df[col] >= 0.2) & (df["MONET_hair"] < 0.3)],
            "level_3": df[(df[col] >= 0.3) & (df["MONET_hair"] < 0.5)],
            "level_4": df[df[col] >= 0.5],
        }

    if subgroup == "drop":
        col = "MONET_gel_water_drop_fluid_dermoscopy_liquid"
        return {
            "level_1": df[df[col] < 0.3],
            "level_2": df[(df[col] >= 0.3) & (df[col] < 0.4)],
            "level_3": df[df[col] >= 0.4],
        }

    if subgroup == "ink":
        col = "MONET_skin_markings_pen_ink_purple_pen"
        return {
            "level_1": df[df[col] < 0.2],
            "level_2": df[(df[col] >= 0.2) & (df[col] < 0.4)],
            "level_3": df[(df[col] >= 0.4) & (df[col] < 0.6)],
            "level_4": df[df[col] >= 0.6],
        }

    raise ValueError(
        f"Unknown ISIC subgroup '{subgroup}'. Expected one of: age, skin_tone, hair, drop, ink."
    )


def compute_isic_pc1(
    df: pd.DataFrame,
    fit_mask=None,
    image_size: int = 64,
    cache_csv: str | None = None,
) -> pd.DataFrame:
    """Project every image onto the first principal component of downscaled RGB pixels.

    Images are resized to image_size x image_size and flattened. The 1-component PCA is fitted
    on the rows where *fit_mask* is True (all rows when None) and every row is projected.
    Returns columns 'pc1' (score along PC1) and 'pc1_dist' (Euclidean distance from the image
    to the PC1 line, i.e. the reconstruction residual). Cached per image_id in *cache_csv*.
    """
    from sklearn.decomposition import PCA

    if cache_csv and os.path.exists(cache_csv):
        cached = pd.read_csv(cache_csv, dtype={"image_id": str}).set_index("image_id")
        if {"pc1", "pc1_dist"} <= set(cached.columns) and df["image_id"].isin(cached.index).all():
            return cached.loc[df["image_id"], ["pc1", "pc1_dist"]].set_index(df.index).astype(float)

    pixels = np.empty((len(df), image_size * image_size * 3), dtype=np.float32)
    for i, path in enumerate(df["image_path"]):
        img = Image.open(path)
        img.draft("RGB", (image_size, image_size))  # fast JPEG downscale while decoding
        img = img.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
        pixels[i] = np.asarray(img, dtype=np.float32).ravel() / 255.0

    fit_mask = np.ones(len(df), dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    pca = PCA(n_components=1).fit(pixels[fit_mask])
    pc1 = pca.transform(pixels)
    dist = np.linalg.norm(pixels - pca.inverse_transform(pc1), axis=1)
    out = pd.DataFrame({"pc1": pc1[:, 0], "pc1_dist": dist}, index=df.index)

    if cache_csv:
        os.makedirs(os.path.dirname(cache_csv) or ".", exist_ok=True)
        out.assign(image_id=df["image_id"].values).to_csv(cache_csv, index=False)
    return out


def build_isic_pc1_slices(
    df: pd.DataFrame,
    n_bins: int = 4,
    bin_by: str = "pc1",
    binning: str = "uniform",
) -> Dict[str, pd.DataFrame]:
    """Split *df* into *n_bins* slices along its PC1 projection.

    bin_by="pc1" bins on the score along PC1 (position of the projection on the line);
    bin_by="dist" bins on the Euclidean distance to the PC1 line ('pc1_dist').
    binning="uniform" gives equal-width bins over the range of *df*; "quantile" gives
    equally populated bins. Returns {"bin_1": ..., "bin_n": ...} ordered by increasing value.
    """
    cols = {"pc1": "pc1", "dist": "pc1_dist"}
    if bin_by not in cols:
        raise ValueError(f"Unknown pc1 bin_by '{bin_by}'. Expected 'pc1' or 'dist'.")
    values = df[cols[bin_by]]

    if binning == "quantile":
        bins = pd.qcut(values, q=n_bins, labels=False)
    elif binning == "uniform":
        bins = pd.cut(values, bins=n_bins, labels=False)
    else:
        raise ValueError(f"Unknown pc1 binning '{binning}'. Expected 'uniform' or 'quantile'.")

    df = df.assign(pc1_bin=bins.astype(int))
    return {f"bin_{b + 1}": df[df["pc1_bin"] == b].reset_index(drop=True) for b in range(n_bins)}


class SkinISICDataset(torch.utils.data.Dataset):
    """Custom dataset for ISIC images."""

    def __init__(self, img_dir, groundtruth_csv_file, transform=None):
        super(SkinISICDataset, self).__init__()

        self.images = []
        self.labels = []

        for _, row in groundtruth_csv_file.iterrows():
            if "image_path" in groundtruth_csv_file.columns:
                self.images.append(str(row["image_path"]))
            else:
                self.images.append(os.path.join(img_dir, str(row["image_id"]) + ".jpg"))
            # label is a scalar class index (argmax of the one-hot vector)
            self.labels.append(int(np.array(row["label"], dtype="float32").argmax()))

        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = np.array(Image.open(self.images[idx]).convert("RGB"))
        if self.transform is not None:
            image = self.transform(image)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        if not isinstance(image, torch.Tensor):
            image = torch.from_numpy(np.asarray(image))
        return image.float(), label
