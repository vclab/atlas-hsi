"""Training loop for ATLAS (two-stage QAT, D3 densification, pruning, learnable endmembers).

Migrated from the research ``train_compression.py``: package-relative imports, a
configurable ``output_dir`` (replaces the old ``_PROJECT_ROOT``-based checkpoint dir),
and the dead ``__main__`` / unused heavy imports (thop, sklearn, matplotlib) removed.
"""
import os
import time
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ms_ssim
from tqdm import tqdm

from .utils import *
from .quantize import *
from .optimizer import Adan

DEFAULT_OUTPUT_DIR = Path("atlas_runs")


class SimpleTrainerHSI:
    """Trains 2D Gaussians to fit a hyperspectral abundance representation."""

    def __init__(
        self,
        ground_truth: torch.Tensor,
        endmember: np.ndarray,
        num_points: int = 2000,
        max_num_points: int = None,
        grow_interval: int = 1000,
        grow_stop_iter: int = 5000,
        qat_start: int = 0,
        prune_interval: int = 100,
        endmember_lr: float = 0,
        sam_weight: float = 0.0,
        A0=None,
        abundance_bits: int = 6,
        cholesky_bits: int = 10,
        lsq_grad_scale: bool = False,
        model_name: str = "GaussianImage_Cholesky_nd",
        iterations: int = 50000,
        model_path=None,
        data_name="HSI",
        image_name=None,
        output_dir=DEFAULT_OUTPUT_DIR,
    ):
        self.device = torch.device("cuda:0")
        torch.cuda.synchronize()
        self.gt_image = ground_truth.to(self.device).half()
        self.endmember = endmember
        self.num_points = num_points
        BLOCK_H, BLOCK_W = 16, 16
        self.H, self.W, self.rank, self.C = (
            self.gt_image.shape[2], self.gt_image.shape[3],
            endmember.shape[0], self.gt_image.shape[1],
        )

        self.iterations = iterations
        self.qat_start = qat_start
        self.log_dir = Path(output_dir) / f"{data_name}/{model_name}_{iterations}_{num_points}_{self.rank}/{image_name}"
        os.makedirs(self.log_dir, exist_ok=True)
        self.image_name = image_name

        torch.cuda.synchronize()
        gpu_memory = torch.cuda.memory_allocated() / (1024 ** 2)  # MB
        print(f"GPU memory GT: {gpu_memory:.2f} MB")

        if model_name == "GaussianImage_Cholesky_nd":
            from .model import GaussianImage_Cholesky_EA
            self.gaussian_model = GaussianImage_Cholesky_EA(
                loss_type="L2", opt_type="adan", num_points=self.num_points,
                GT=self.gt_image, E=self.endmember, H=self.H, W=self.W, C=self.C,
                rank=self.rank, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W,
                device=self.device, lr=5e-3,
                max_num_points=max_num_points if max_num_points is not None else self.num_points,
                grow_interval=grow_interval, grow_stop_iter=grow_stop_iter,
                prune_interval=prune_interval, endmember_lr=endmember_lr,
                sam_weight=sam_weight, A0=A0,
                abundance_bits=abundance_bits, cholesky_bits=cholesky_bits,
                lsq_grad_scale=lsq_grad_scale).to(self.device)

        torch.cuda.synchronize()
        model_gpu_memory = torch.cuda.memory_allocated() / (1024 ** 2)  # MB
        print(f"GPU memory after model initialization: {model_gpu_memory:.2f} MB "
              f"(Model size: {model_gpu_memory - gpu_memory:.2f} MB)")
        self.logwriter = LogWriter(self.log_dir)

        if model_path is not None:
            print(f"loading model path:{model_path}")
            checkpoint = torch.load(model_path, map_location=self.device)
            model_dict = self.gaussian_model.state_dict()
            pretrained_dict = {k: v for k, v in checkpoint.items() if k in model_dict}
            model_dict.update(pretrained_dict)
            self.gaussian_model.load_state_dict(model_dict)

    def _load_snapshot(self, state_dict):
        """Load a saved best model. D3 growth and pruning change the number of Gaussians N,
        so the per-Gaussian tensors are resized first when the snapshot has a different N."""
        model = self.gaussian_model
        N = state_dict['_xyz'].shape[0]
        if N != model._xyz.shape[0]:
            device = model._xyz.device
            model._xyz = nn.Parameter(torch.zeros(N, 2, device=device))
            model._cholesky = nn.Parameter(torch.zeros(N, 3, device=device))
            model._features_dc = nn.Parameter(torch.zeros(N, model.rank, device=device))
            model._opacity = torch.ones(N, 1, device=device)
            # cholesky_bound is a fixed (1, 3) buffer (broadcasts over N) — no resize needed.
        model.load_state_dict(state_dict)

    def train(self):
        psnr_list, iter_list = [], []
        progress_bar = tqdm(range(1, self.iterations + 1), desc="Training progress")
        self.gaussian_model.train()
        start_time = time.time()
        best_psnr = 0
        best_num_points = self.gaussian_model._xyz.shape[0]
        # Always bound, even if QAT starts on iter 1 or no iter beats the initial PSNR.
        best_model_dict = copy.deepcopy(self.gaussian_model.state_dict())
        for iter in range(1, self.iterations + 1):
            # QAT transition
            if self.qat_start > 0 and iter == self.qat_start:
                print(f"\n[QAT] Transition at iter {iter}: loading best warmup model (PSNR {best_psnr:.2f})")
                self._load_snapshot(best_model_dict)
                self.gaussian_model.enable_quantization()
                lr = self.gaussian_model.scheduler.get_last_lr()[0]
                self.gaussian_model.optimizer = Adan(self.gaussian_model._gaussian_params(), lr=lr)
                self.gaussian_model.scheduler = torch.optim.lr_scheduler.StepLR(
                    self.gaussian_model.optimizer, step_size=3000, gamma=0.5)
                # Reset endmember optimizer at QAT transition
                if self.gaussian_model.endmember_lr > 0:
                    self.gaussian_model.endmember_optimizer = torch.optim.Adam(
                        [self.gaussian_model._endmember_raw], lr=self.gaussian_model.endmember_lr)
                    self.gaussian_model.endmember_scheduler = torch.optim.lr_scheduler.StepLR(
                        self.gaussian_model.endmember_optimizer, step_size=3000, gamma=0.5)
                best_psnr = 0  # Reset to track best QAT model
                print(f"[QAT] Quantization enabled. LR={lr:.6f}")

            loss, psnr = self.gaussian_model.train_iter_quantize(current_iter=iter)
            psnr_list.append(psnr)
            iter_list.append(iter)
            if best_psnr < psnr:
                best_psnr = psnr
                best_model_dict = copy.deepcopy(self.gaussian_model.state_dict())
                best_num_points = self.gaussian_model._xyz.shape[0]
            with torch.no_grad():
                if iter % 10 == 0:
                    progress_bar.set_postfix({
                        "Loss": f"{loss.item():.7f}", "Total PSNR": f"{psnr:.4f},",
                        "N": f"{self.gaussian_model._xyz.shape[0]}"})
                    progress_bar.update(10)

        end_time = time.time() - start_time
        progress_bar.close()
        psnr_value, ms_ssim_value, sam, bpppb = self.test()
        torch.save(self.gaussian_model.state_dict(), self.log_dir / "gaussian_model.pth.tar")
        self._load_snapshot(best_model_dict)
        best_psnr_value, best_ms_ssim_value, best_sam, best_bpppb = self.test(True)
        torch.save(best_model_dict, self.log_dir / "gaussian_model.best.pth.tar")
        # Emit the real compressed bitstream (only meaningful for a quantized model).
        if self.gaussian_model.qat_enabled:
            from . import codec
            bpath = self.log_dir / "compressed.atlas"
            nbytes = codec.write_bitstream(self.gaussian_model, bpath)
            meta, arrays = codec.read_bitstream(bpath)
            self.logwriter.write(
                "Bitstream: {} ({:.1f} KiB, file bpppb {:.4f}, payload bpppb {:.4f})".format(
                    bpath.name, nbytes / 1024, nbytes * 8 / (self.H * self.W * self.C),
                    codec.payload_bpppb(meta, arrays)))
        with torch.no_grad():
            self.gaussian_model.eval()
            test_start_time = time.time()
            for i in range(100):
                _ = self.gaussian_model.forward_quantize()
            test_end_time = (time.time() - test_start_time) / 100

        self.logwriter.write("Training Complete in {:.4f}s, Eval time:{:.8f}s, FPS:{:.4f}".format(
            end_time, test_end_time, 1 / test_end_time))
        torch.save(self.gaussian_model.state_dict(), self.log_dir / "gaussian_model.pth.tar")
        return (psnr_value, ms_ssim_value, end_time, test_end_time, 1 / test_end_time,
                bpppb, best_psnr_value, best_ms_ssim_value, best_sam, best_bpppb)

    @staticmethod
    def _ms_ssim_chunked(recon, ref, win_size, max_ch=16):
        """MS-SSIM averaged over spectral channels, computed in channel chunks so peak
        memory scales with the chunk size, not the full band count. ``size_average=True``
        averages the score over (N, C), so a channel-count-weighted mean of chunk scores
        is numerically exact -- but a full-band cube (e.g. Chikusei's 128, WHU-Hi's 270
        at multi-megapixel resolution) builds gaussian pyramids that overflow even a 40 GB
        A100, while a 16-band slice does not."""
        C = recon.shape[1]
        if C <= max_ch:
            return ms_ssim(recon, ref, data_range=1, size_average=True, win_size=win_size).item()
        total, count = 0.0, 0
        for s in range(0, C, max_ch):
            e = min(s + max_ch, C)
            v = ms_ssim(recon[:, s:e], ref[:, s:e], data_range=1,
                        size_average=True, win_size=win_size).item()
            total += v * (e - s)
            count += (e - s)
        return total / count

    def test(self, best=False):
        self.gaussian_model.eval()
        with torch.no_grad():
            out = self.gaussian_model.forward_quantize()
            unit_bit = out["unit_bit"]
            A = out["render"].float()
            E = FakeQuantizationHalf.apply(self.gaussian_model.endmember_activated.to(torch.float32))
            I = A @ E
            del A, E, out
            I = I.view(-1, self.H, self.W, self.C).permute(0, 3, 1, 2).contiguous()

            # Per-channel MSE → per-channel PSNR → mean PSNR. The reduction='none' temporary
            # is a full-cube tensor; reduce and drop it before MS-SSIM so it is not held
            # resident alongside the pyramids (matters on multi-megapixel cubes).
            mse_per_channel_avg = F.mse_loss(I, self.gt_image, reduction='none').mean(dim=(0, 2, 3))
            psnr = mean_band_psnr(mse_per_channel_avg).item()
            del mse_per_channel_avg

        # MS-SSIM does 4 downsamplings, so it needs min(H, W) > (win_size - 1) * 2**4
        # (= 96 for win_size=7). Tiny cubes (e.g. the quickstart fixture) fall below this
        # floor; report NaN rather than crashing the whole run. PSNR/bpppb stay valid.
        ms_ssim_win = 7
        if min(self.H, self.W) > (ms_ssim_win - 1) * 2 ** 4:
            ms_ssim_value = self._ms_ssim_chunked(I, self.gt_image.float(), ms_ssim_win)
        else:
            ms_ssim_value = float("nan")
        mean_sam = compute_sam(
            self.gt_image.squeeze(0).permute(1, 2, 0).cpu().numpy(),
            I.squeeze(0).permute(1, 2, 0).cpu().numpy())

        m_bit, s_bit, r_bit, c_bit = unit_bit
        e_bit = self.rank * self.C * 16
        bpppb = (m_bit + s_bit + r_bit + c_bit + e_bit) / self.H / self.W / self.C

        strings = "Best Test" if best else "Test"
        self.logwriter.write("{} PSNR:{:.4f}, MS_SSIM:{:.6f}, bpppb:{:.4f}".format(
            strings, psnr, ms_ssim_value, bpppb))
        return psnr, ms_ssim_value, mean_sam, bpppb


def train_nd(gt, endmember, image_name, iterations, num_points, max_num_points=None,
             grow_interval=1000, grow_stop_iter=5000, qat_start=0,
             prune_interval=100, endmember_lr=0, sam_weight=0.0, A0=None,
             abundance_bits=6, cholesky_bits=10, lsq_grad_scale=False,
             model_name="GaussianImage_Cholesky_nd", output_dir=DEFAULT_OUTPUT_DIR):
    """Train an ATLAS representation for a single cube and log the result."""
    logwriter = LogWriter(Path(output_dir) / f"compression/{model_name}_{iterations}_{num_points}")
    trainer = SimpleTrainerHSI(
        ground_truth=gt, endmember=endmember, num_points=num_points,
        max_num_points=max_num_points, grow_interval=grow_interval,
        grow_stop_iter=grow_stop_iter, qat_start=qat_start,
        prune_interval=prune_interval,
        endmember_lr=endmember_lr, sam_weight=sam_weight, A0=A0,
        abundance_bits=abundance_bits, cholesky_bits=cholesky_bits,
        lsq_grad_scale=lsq_grad_scale,
        iterations=iterations, model_name=model_name,
        image_name=image_name, output_dir=output_dir)
    (psnr, ms_ssim_v, training_time, eval_time, eval_fps, bpppb,
     best_psnr_value, best_ms_ssim_value, best_sam, best_bpppb) = trainer.train()
    logwriter.write(
        "{}: {}x{}x{}, Rank: {}, bpppb: {:.4f}, PSNR:{:.4f}, MS-SSIM:{:.4f}, "
        "Best bpppb: {:.4f}, Best PSNR:{:.4f}, Best MS-SSIM:{:.4f}, Best SAM: {:.4f}, "
        "Training:{:.4f}s, Eval:{:.8f}s, FPS:{:.4f}".format(
            image_name, trainer.H, trainer.W, trainer.C, trainer.rank, bpppb, psnr, ms_ssim_v,
            best_bpppb, best_psnr_value, best_ms_ssim_value, best_sam,
            training_time, eval_time, eval_fps))
    return {
        "psnr": psnr, "ms_ssim": ms_ssim_v, "bpppb": bpppb,
        "best_psnr": best_psnr_value, "best_ms_ssim": best_ms_ssim_value,
        "best_sam": best_sam, "best_bpppb": best_bpppb,
        "training_time": training_time, "eval_fps": eval_fps,
    }
