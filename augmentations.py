import random
import numpy as np
from PIL import Image, ImageFilter
from torchvision import transforms


class RandomBackgroundSwap:
    """Replace PlantVillage studio backgrounds with diverse synthetic backgrounds.

    PlantVillage images are mostly captured on uniform gray/tan studio boards,
    which causes CNNs to memorize background brightness when classifying healthy
    leaves. Replacing the estimated border background with white, bright sky,
    soft natural foliage/soil textures, or neutral tones reduces domain shift.
    """

    def __init__(self, p=0.45, border_px=8, dist_threshold=24.0):
        self.p = p
        self.border_px = border_px
        self.dist_threshold = dist_threshold

    def _estimate_foreground_mask(self, rgb_arr):
        h, w, _ = rgb_arr.shape
        b = min(self.border_px, h // 6, w // 6)
        border = np.concatenate(
            [
                rgb_arr[:b, :, :].reshape(-1, 3),
                rgb_arr[-b:, :, :].reshape(-1, 3),
                rgb_arr[:, :b, :].reshape(-1, 3),
                rgb_arr[:, -b:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_rgb = np.median(border, axis=0)
        dist = np.linalg.norm(rgb_arr - bg_rgb, axis=2)

        # Preserve distinctly green plant pixels unless the border itself is green.
        r, g, b_ch = rgb_arr[:, :, 0], rgb_arr[:, :, 1], rgb_arr[:, :, 2]
        is_green_leaf = (g > r + 8.0) & (g > b_ch + 6.0)
        border_is_green = bg_rgb[1] > bg_rgb[0] + 8.0 and bg_rgb[1] > bg_rgb[2] + 6.0

        # Also treat near-black rotation padding from pre-augmented images as background.
        is_black_pad = rgb_arr.max(axis=2) < 12.0

        fg_soft = np.clip((dist - (self.dist_threshold - 8.0)) / 18.0, 0.0, 1.0)
        if not border_is_green:
            fg_soft = np.where(is_green_leaf, np.maximum(fg_soft, 0.9), fg_soft)
        fg_soft = np.where(is_black_pad, 0.0, fg_soft)
        return fg_soft

    def _sample_background(self, h, w):
        mode = random.choice(["white", "sky_gradient", "natural_blur", "solid_neutral"])

        if mode == "white":
            val = random.randint(232, 255)
            tint = np.array([val, min(255, val + random.randint(-4, 4)), min(255, val + random.randint(-4, 4))], dtype=np.float32)
            bg = np.broadcast_to(tint, (h, w, 3)).copy()
            noise = np.random.normal(0.0, 3.0, (h, w, 3)).astype(np.float32)
            return np.clip(bg + noise, 0, 255)

        if mode == "sky_gradient":
            top = np.array(
                [random.randint(190, 245), random.randint(210, 250), random.randint(220, 255)],
                dtype=np.float32,
            )
            bottom = np.array(
                [random.randint(225, 255), random.randint(230, 255), random.randint(225, 255)],
                dtype=np.float32,
            )
            alpha = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
            return top * (1.0 - alpha) + bottom * alpha

        if mode == "natural_blur":
            palette = random.choice([
                # Blurred green foliage
                ((35, 110), (75, 165), (25, 95)),
                # Soil / bark
                ((55, 135), (45, 110), (35, 90)),
                # Bright sunlit outdoor backdrop
                ((140, 225), (155, 235), (120, 200)),
            ])
            grid_h, grid_w = max(4, h // 16), max(4, w // 16)
            small = np.stack(
                [
                    np.random.uniform(palette[0][0], palette[0][1], (grid_h, grid_w)),
                    np.random.uniform(palette[1][0], palette[1][1], (grid_h, grid_w)),
                    np.random.uniform(palette[2][0], palette[2][1], (grid_h, grid_w)),
                ],
                axis=-1,
            ).astype(np.uint8)
            bg_img = Image.fromarray(small).resize((w, h), Image.Resampling.BILINEAR)
            bg_img = bg_img.filter(ImageFilter.GaussianBlur(radius=6))
            return np.asarray(bg_img, dtype=np.float32)

        # solid_neutral
        base = np.array(
            [random.randint(70, 220), random.randint(70, 220), random.randint(70, 220)],
            dtype=np.float32,
        )
        return np.broadcast_to(base, (h, w, 3)).copy()

    def __call__(self, image):
        if random.random() > self.p:
            return image

        rgb_arr = np.asarray(image, dtype=np.float32)
        h, w, _ = rgb_arr.shape
        fg_soft = self._estimate_foreground_mask(rgb_arr)
        fg_ratio = float((fg_soft > 0.5).mean())

        # Skip swapping if the mask looks degenerate (too tiny or covers whole frame).
        if fg_ratio < 0.12 or fg_ratio > 0.92:
            return image

        mask_img = Image.fromarray((fg_soft * 255).astype(np.uint8), mode="L")
        mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=1.5))
        alpha = (np.asarray(mask_img, dtype=np.float32) / 255.0)[:, :, None]

        bg_arr = self._sample_background(h, w)
        blended = rgb_arr * alpha + bg_arr * (1.0 - alpha)
        return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def build_train_transforms(image_size, mean, std):
    """Build leaf training transforms (with and without background swap)."""
    spatial_and_color = [
        transforms.RandomResizedCrop(
            image_size,
            scale=(0.55, 1.0),
            ratio=(0.8, 1.25),
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=30),
        transforms.RandomPerspective(distortion_scale=0.15, p=0.25),
        transforms.ColorJitter(
            brightness=0.3,
            contrast=0.3,
            saturation=0.3,
            hue=0.04,
        ),
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.2))],
            p=0.2,
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
    ]

    leaf_transform = transforms.Compose(
        [RandomBackgroundSwap(p=0.45)] + spatial_and_color
    )
    background_transform = transforms.Compose(spatial_and_color)
    return leaf_transform, background_transform


def build_eval_transform(image_size, mean, std):
    """Build deterministic evaluation/inference image transform."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
