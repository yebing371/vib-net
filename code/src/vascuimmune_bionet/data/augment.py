from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PhotographTransform:
    flip_probability: float = 0.5
    rotation_degrees: float = 15.0
    brightness_jitter: float = 0.10
    contrast_jitter: float = 0.10
    scale_minimum: float = 0.90
    crop_probability: float = 0.5


@dataclass(frozen=True)
class FundusAugmentation:
    transform: PhotographTransform
    shared_across_comparators: bool = True

    def apply(self, image: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        output = image
        if torch.rand(1, generator=generator).item() < self.transform.flip_probability:
            output = torch.flip(output, dims=[-1])
        angle = (torch.rand(1, generator=generator).item() * 2.0 - 1.0) * self.transform.rotation_degrees
        output = rotate_image(output, angle)
        output = jitter_photometry(
            output,
            brightness=self.transform.brightness_jitter,
            contrast=self.transform.contrast_jitter,
            generator=generator,
        )
        if torch.rand(1, generator=generator).item() < self.transform.crop_probability:
            output = scale_image(output, self.transform.scale_minimum, generator)
        return output

    def apply_batch(self, images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        return torch.stack([self.apply(image, generator) for image in images], dim=0)


def rotate_image(image: torch.Tensor, angle_degrees: float) -> torch.Tensor:
    radians = float(angle_degrees) * 3.141592653589793 / 180.0
    cosine = float(torch.cos(torch.tensor(radians)))
    sine = float(torch.sin(torch.tensor(radians)))
    matrix = torch.tensor([[cosine, -sine, 0.0], [sine, cosine, 0.0]], dtype=image.dtype, device=image.device)
    grid = torch.nn.functional.affine_grid(
        matrix.unsqueeze(0), list(image.unsqueeze(0).shape), align_corners=False
    )
    return torch.nn.functional.grid_sample(
        image.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False
    ).squeeze(0)


def jitter_photometry(
    image: torch.Tensor,
    brightness: float,
    contrast: float,
    generator: torch.Generator,
) -> torch.Tensor:
    brightness_scale = 1.0 + (torch.rand(1, generator=generator).item() * 2.0 - 1.0) * brightness
    contrast_scale = 1.0 + (torch.rand(1, generator=generator).item() * 2.0 - 1.0) * contrast
    mean = image.mean(dim=(-2, -1), keepdim=True)
    return (image - mean) * contrast_scale + mean * brightness_scale


def scale_image(image: torch.Tensor, scale_minimum: float, generator: torch.Generator) -> torch.Tensor:
    scale = scale_minimum + (1.0 - scale_minimum) * torch.rand(1, generator=generator).item()
    matrix = torch.tensor([[scale, 0.0, 0.0], [0.0, scale, 0.0]], dtype=image.dtype, device=image.device)
    grid = torch.nn.functional.affine_grid(
        matrix.unsqueeze(0), list(image.unsqueeze(0).shape), align_corners=False
    )
    return torch.nn.functional.grid_sample(
        image.unsqueeze(0), grid, mode="bilinear", padding_mode="border", align_corners=False
    ).squeeze(0)


def build_generator(seed: int, device: torch.device | None = None) -> torch.Generator:
    generator = torch.Generator(device=device if device is not None else "cpu")
    generator.manual_seed(seed)
    return generator
