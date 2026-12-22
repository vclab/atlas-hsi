"""Cubes with an all-zero band (common in tiled satellite data), and warm-up snapshots taken
before a D3 growth step. An all-zero band used to give an infinite training PSNR, so the best
warm-up model stayed the first one. The fit then failed at the QAT switch when D3 had grown
the model ("size mismatch for _xyz"), or lost quality when it had not.
"""
import math

import numpy as np
import pytest


def test_mean_band_psnr_is_finite_for_an_exact_band():
    import torch

    from atlas.utils import mean_band_psnr

    mse = torch.tensor([0.0, 1e-3])
    assert mean_band_psnr(mse).item() == pytest.approx((120 + 30) / 2, abs=1e-3)


def test_mean_band_psnr_is_unchanged_for_ordinary_bands():
    import torch

    from atlas.utils import mean_band_psnr

    mse = torch.logspace(-11.9, 0, 200)
    assert torch.equal(mean_band_psnr(mse), (10 * torch.log10(1.0 / mse)).mean())


def _train(tmp_path, zero_bands, **kwargs):
    import harness
    import torch

    from atlas import codec, data
    from atlas.endmember import nmf_initialization
    from atlas.train import SimpleTrainerHSI

    harness._prepare_cuda()
    torch.manual_seed(0)
    cube = np.load(harness.REPO / "examples" / "tiny_cube.npy").astype(np.float32)
    cube[..., zero_bands] = 0
    init = str(tmp_path / "init")
    bands_first = np.transpose(cube, (2, 0, 1)).reshape(cube.shape[2], -1)
    nmf_initialization(bands_first, 4, "tiny", init_dir=init)
    trainer = SimpleTrainerHSI(
        ground_truth=data.to_tensor(cube), endmember=data.load_endmember("tiny", 4, init_dir=init),
        A0=data.load_abundance("tiny", 4, init_dir=init), image_name="tiny",
        num_points=300, max_num_points=600, grow_interval=100, grow_stop_iter=200,
        iterations=600, qat_start=300, output_dir=tmp_path / "runs", **kwargs)
    result = trainer.train()
    blob = tmp_path / "tiny.atlas"
    codec.write_bitstream(trainer.gaussian_model, blob)
    return cube, codec.decompress(blob), result


@pytest.mark.gpu
@pytest.mark.parametrize("endmember_lr", [0, 1e-4])
def test_zero_band_cube_trains_through_d3_and_qat(tmp_path, endmember_lr):
    import harness

    cube, recon, result = _train(tmp_path, [0, 7], endmember_lr=endmember_lr)
    assert recon.shape == cube.shape
    assert math.isfinite(result[0])  # last Test PSNR
    assert harness.mean_psnr(cube, recon) == pytest.approx(result[6], abs=0.05)  # best Test PSNR
    used = [b for b in range(cube.shape[2]) if b not in (0, 7)]
    assert harness.mean_psnr(cube[..., used], recon[..., used]) > 20


@pytest.mark.gpu
def test_snapshot_from_before_growth_loads(tmp_path):
    import copy

    import torch

    from atlas.train import SimpleTrainerHSI

    trainer = SimpleTrainerHSI(
        ground_truth=torch.rand(1, 20, 32, 32), endmember=np.full((4, 20), 0.5, np.float32),
        image_name="t", num_points=100, output_dir=tmp_path)
    model = trainer.gaussian_model
    before = copy.deepcopy(model.state_dict())
    model._xyz = torch.nn.Parameter(torch.zeros(150, 2, device=model._xyz.device))
    model._cholesky = torch.nn.Parameter(torch.zeros(150, 3, device=model._xyz.device))
    model._features_dc = torch.nn.Parameter(torch.zeros(150, model.rank, device=model._xyz.device))
    model._opacity = torch.ones(150, 1, device=model._xyz.device)
    trainer._load_snapshot(before)
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
