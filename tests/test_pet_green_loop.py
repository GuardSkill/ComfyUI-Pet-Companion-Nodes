from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image


MODULE_PATH = Path(__file__).resolve().parents[1] / "pet_green_loop.py"


def load_module(output_dir: Path):
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.get_output_directory = lambda: str(output_dir)
    sys.modules["folder_paths"] = folder_paths
    spec = importlib.util.spec_from_file_location("pet_green_loop", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def sample_frames() -> torch.Tensor:
    frames = np.zeros((5, 64, 64, 3), dtype=np.float32)
    frames[..., 1] = 1.0
    for index in range(5):
        frames[index, 16:48, 20 + index : 44 + index] = (0.80, 0.20, 0.10)
    return torch.from_numpy(frames)


def test_keyer_exports_closed_animated_webp(tmp_path):
    module = load_module(tmp_path)
    result = module.PetChromaKeyClosedLoopWebP().key_and_save(
        sample_frames(), "test/loop", 24.0, "#00FF00", 0.20, 0.10, 0.85, True, True, 100
    )
    preview, mask, saved = result["result"]
    assert preview.shape == (5, 64, 64, 3)
    assert mask.shape == (5, 64, 64)
    assert torch.equal(mask[0], mask[-1])
    assert float(mask[0, 0, 0]) == 0.0
    assert float(mask[0, 32, 32]) > 0.99
    webp = Image.open(saved)
    assert webp.n_frames == 5


def test_normalizer_preserves_interior_subject(tmp_path):
    module = load_module(tmp_path)
    source = sample_frames()[:1]
    normalized = module.PetNormalizeGreenFirstFrame().normalize(source, "#00FF00", 0.30, 1)[0]
    assert torch.allclose(normalized[0, 0, 0], torch.tensor([0.0, 1.0, 0.0]))
    expected = torch.tensor([204, 51, 25], dtype=torch.float32) / 255.0
    assert torch.allclose(normalized[0, 32, 32], expected)


def test_normalizer_composites_rgba_instead_of_revealing_hidden_rgb(tmp_path):
    module = load_module(tmp_path)
    source = torch.zeros((1, 64, 64, 4), dtype=torch.float32)
    source[..., :3] = 0.45  # Invisible grey RGB left by an image generator.
    source[:, 20:44, 20:44, :3] = torch.tensor((0.8, 0.2, 0.1))
    source[:, 20:44, 20:44, 3] = 1.0
    source[:, 19, 20:44, 3] = 0.5
    output = module.PetNormalizeGreenFirstFrame().normalize(source, "#00FF00", 0.30, 1)[0]
    assert torch.allclose(output[0, 0, 0], torch.tensor((0.0, 1.0, 0.0)))
    assert torch.allclose(output[0, 32, 32], torch.tensor((0.8, 0.2, 0.1)), atol=0.005)
    assert float(output[0, 19, 22, 1]) > 0.5


def test_square_union_crop_uses_one_stable_box_with_padding(tmp_path):
    module = load_module(tmp_path)
    frames = []
    for left in (20, 24, 28):
        frame = np.zeros((80, 100, 4), dtype=np.uint8)
        frame[20:60, left:left + 30] = (200, 50, 20, 255)
        frames.append(frame)
    cropped = module._square_union_crop(frames, alpha_threshold=96, padding_percent=10.0)
    # Union bounds are x=20..58 and y=20..60: 40px square + 4px per side.
    assert [frame.shape for frame in cropped] == [(48, 48, 4)] * 3
    assert np.all(cropped[0][:4, :, 3] == 0)
    assert np.all(cropped[-1][:, -4:, 3] == 0)


def test_gif_auto_crop_exports_dynamic_square_canvas(tmp_path):
    module = load_module(tmp_path)
    result = module.PetChromaKeyClosedLoopGIF().key_and_save_gif(
        sample_frames(), "test/cropped", 24.0, "#00FF00", 0.16, 0.08,
        0.90, 96, False, True, 8.0,
    )
    preview, mask, saved = result["result"]
    assert preview.shape[1] == preview.shape[2]
    assert preview.shape[1] < 64
    assert mask.shape[1:] == preview.shape[1:3]
    gif = Image.open(saved)
    assert gif.size[0] == gif.size[1] == preview.shape[1]
    assert gif.n_frames == 5
