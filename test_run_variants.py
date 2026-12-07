"""Regression tests for demo selection and checkpoint settings; no training."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch
from compare_smooth_sigmas import new_model, infer, prepare_image

ROOT = Path(__file__).resolve().parent


class TestRunVariants(unittest.TestCase):
    def test_saved_demo_variants(self):
        saved = ROOT / 'smooth_sigma_results'
        if not all((saved / name).is_file() for name in ('original.pt', 'smooth.pt')):
            self.skipTest('Local trained original.pt and smooth.pt required')
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            for name in ('original.pt', 'smooth.pt'):
                shutil.copy2(saved / name, out / name)
            env = dict(os.environ, MPLBACKEND='Agg', PYTHONDONTWRITEBYTECODE='1')

            def run(script):
                return subprocess.run([sys.executable, str(ROOT / script),
                                       '--output', str(out), '--no-show'],
                                      cwd=temp, env=env, capture_output=True, text=True)

            result = run('run_smooth.py')
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((out / 'demo_metrics.json').read_text())
            self.assertEqual(set(report['results']), {'original', 'smooth'})
            self.assertNotIn('delta_edge_minus_original', report)
            for name in ('original', 'smooth'):
                np.testing.assert_array_equal(np.load(out / f'{name}_denoised.npy'),
                                              np.load(saved / f'{name}_denoised.npy'))
            before = (out / 'demo_metrics.json').read_bytes()
            result = run('run_all.py')
            self.assertEqual(result.returncode, 2)
            self.assertIn('edge_aware.pt', result.stderr)
            self.assertNotIn('Traceback', result.stderr)
            self.assertEqual(before, (out / 'demo_metrics.json').read_bytes())

            # Temporary fixture only: reuse weights to test settings restoration.
            # This is NOT a trained Edge-Aware result or a quality experiment.
            cp = torch.load(out / 'smooth.pt', weights_only=True, map_location='cpu')
            cp.update(edge_aware=True, edge_sensitivity=3.25)
            torch.save(cp, out / 'edge_aware.pt')
            torch.set_num_threads(4)
            device = torch.device('cpu')
            model = new_model(cp['config'], cp['strength'], device,
                              edge_aware=True, edge_sensitivity=3.25)
            model.load_state_dict(cp['state_dict'])
            noisy = prepare_image(np.load(ROOT / 'noisy.npy'), device)
            expected, _, _ = infer(model, noisy, device)
            result = run('run_all.py')
            self.assertEqual(result.returncode, 0, result.stderr)
            np.testing.assert_array_equal(expected, np.load(out / 'edge_aware_denoised.npy'))
            report = json.loads((out / 'demo_metrics.json').read_text())
            self.assertEqual(set(report['results']), {'original', 'smooth', 'edge_aware'})
            self.assertTrue(report['results']['edge_aware']['edge_aware'])
            self.assertIn('delta_edge_minus_smooth', report)
            self.assertTrue((out / 'comparison_ct.png').is_file())
            self.assertTrue((out / 'comparison_sigmas.png').is_file())


if __name__ == '__main__':
    unittest.main()
