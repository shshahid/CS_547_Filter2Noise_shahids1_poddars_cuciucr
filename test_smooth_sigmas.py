"""Small numerical checks; no new test dependencies."""
import copy
import io
import unittest
import numpy as np
import torch
import torch.nn.functional as F
from filter2noise import DenoisingPipeline, LossFunction
from compare_smooth_sigmas import boundary_jumps, figures
import matplotlib.pyplot as plt
import tempfile
from pathlib import Path
import subprocess
import types


class SmoothSigmaTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(77)
        self.x = torch.rand(1, 1, 32, 32)
        self.base = DenoisingPipeline()
        self.base(self.x)  # Initialize LazyLinear modules.

    def test_zero_is_exact_and_nearest_is_patch_constant(self):
        other = DenoisingPipeline(sigma_smoothing=0)
        other.load_state_dict(self.base.state_dict())
        a, maps = self.base(self.x, True)
        self.assertTrue(torch.equal(a, other(self.x)))
        for s in maps:
            low = s[:, ::8, ::8].permute(0, 3, 1, 2)
            expected = F.interpolate(low, size=(32, 32), mode='nearest').permute(0, 2, 3, 1)
            self.assertTrue(torch.equal(s, expected))

    def test_preserved_baseline_against_git_head(self):
        # Compare against the untouched committed implementation, not another
        # instance of the edited class. Run while HEAD is the baseline revision.
        source = subprocess.check_output(['git', 'show', '8a30f2730ffc6aa2280f30b73f2417003d7d41dd:filter2noise.py'],
                                         cwd=Path(__file__).parent, text=True, encoding='utf-8')
        original = types.ModuleType('baseline_reference')
        exec(compile(source, '<baseline_reference>', 'exec'), original.__dict__)
        model = original.DenoisingPipeline()
        model.load_state_dict(self.base.state_dict())
        old_output, old_maps = model(self.x, True)
        new_output, new_maps = self.base(self.x, True)
        torch.testing.assert_close(new_output, old_output, rtol=0, atol=0)
        for old, new in zip(old_maps, new_maps):
            torch.testing.assert_close(old, new, rtol=0, atol=0)

    def test_bilinear_maps_used_gradients_and_checkpoint(self):
        smooth = copy.deepcopy(self.base)
        for stage in smooth.stages:
            stage.sigma_predictor.sigma_smoothing = 1
        predictor = self.base.stages[0].sigma_predictor
        nearest = predictor(self.x)
        expected = F.interpolate(nearest[:, ::8, ::8].permute(0, 3, 1, 2),
                                 size=(32, 32), mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
        output, sigmas = smooth(self.x, True)
        torch.testing.assert_close(sigmas[0], expected)
        self.assertEqual(output.shape, self.x.shape)
        self.assertFalse(torch.equal(output, self.base(self.x)))
        # Untrained attention can predict essentially constant maps: use a known
        # nonconstant patch grid to measure interpolation, above roundoff noise.
        grid = torch.arange(1, 17, dtype=torch.float32).view(1, 1, 4, 4).repeat(1, 3, 1, 1)
        hard = F.interpolate(grid, size=(32, 32), mode='nearest').permute(0, 2, 3, 1)
        soft = F.interpolate(grid, size=(32, 32), mode='bilinear', align_corners=False).permute(0, 2, 3, 1)
        self.assertLess(sum(boundary_jumps(soft).values()), sum(boundary_jumps(hard).values()))
        for s in sigmas:
            self.assertTrue(torch.isfinite(s).all() and (s > 0).all())
        for model in [self.base, smooth]:
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            optimizer.zero_grad()
            LossFunction('cpu', lambda_=400)(self.x, model).backward()
            for stage in model.stages:
                grad = stage.sigma_predictor.sigma_proj.weight.grad
                self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
            optimizer.step()
        buffer = io.BytesIO()
        torch.save(smooth.state_dict(), buffer)
        buffer.seek(0)
        loaded = DenoisingPipeline(sigma_smoothing=1)
        loaded.load_state_dict(torch.load(buffer, weights_only=True))
        torch.testing.assert_close(loaded(self.x), smooth(self.x), rtol=0, atol=0)

    def test_invalid_strength_and_plot_layout(self):
        for strength in [-1, 2, float('nan')]:
            with self.assertRaises(ValueError):
                DenoisingPipeline(sigma_smoothing=strength)
        with torch.no_grad():
            out, maps = self.base(self.x, True)
        result = {'image': out.numpy()[0, 0], 'sigmas': maps, 'metrics':
                  {'psnr_noisy': 20, 'ssim_noisy': .8, 'psnr_denoised': 21, 'ssim_denoised': .9}}
        with tempfile.TemporaryDirectory() as directory:
            figures(self.x.numpy()[0, 0], self.x.numpy()[0, 0],
                    {'original': result, 'smooth': result}, Path(directory))
            counts = [sum(len(ax.images) for ax in plt.figure(i).axes) for i in plt.get_fignums()]
            self.assertEqual(counts, [4, 12])
            plt.close('all')

    def test_stage_and_channel_strengths(self):
        selective = DenoisingPipeline(sigma_stage_strengths=[[1, 0, 0.5], [0, 0, 0]])
        selective.load_state_dict(self.base.state_dict())
        nearest = self.base.stages[0].sigma_predictor(self.x)
        bilinear = F.interpolate(nearest[:, ::8, ::8].permute(0,3,1,2),
                                 size=(32,32),mode='bilinear',align_corners=False).permute(0,2,3,1)
        output, maps = selective(self.x, True)
        torch.testing.assert_close(maps[0][...,0],bilinear[...,0])
        torch.testing.assert_close(maps[0][...,1],nearest[...,1],rtol=0,atol=0)
        torch.testing.assert_close(maps[0][...,2],0.5*(bilinear[...,2]+nearest[...,2]))
        self.assertEqual(selective.stages[1].sigma_predictor.sigma_smoothing,(0.,0.,0.))
        LossFunction('cpu')(self.x,selective).backward()
        for p in selective.parameters():
            self.assertTrue(p.grad is not None and torch.isfinite(p.grad).all())
        uniform = DenoisingPipeline(sigma_smoothing=1)
        matrix = DenoisingPipeline(sigma_stage_strengths=[[1,1,1],[1,1,1]])
        uniform.load_state_dict(self.base.state_dict())
        matrix.load_state_dict(self.base.state_dict())
        torch.testing.assert_close(uniform(self.x),matrix(self.x),rtol=0,atol=0)
        zero = DenoisingPipeline(sigma_stage_strengths=[[0,0,0],[0,0,0]])
        zero.load_state_dict(self.base.state_dict())
        torch.testing.assert_close(zero(self.x),self.base(self.x),rtol=0,atol=0)
        for setting in [[[1,1]], [[1,1,2],[0,0,0]], [[1,1,1]]]:
            with self.assertRaises(ValueError):
                DenoisingPipeline(sigma_stage_strengths=setting)


if __name__ == '__main__':
    unittest.main()
