"""Train a matched baseline/extension pair, or demonstrate saved models."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

from filter2noise import (DenoisingPipeline, LossFunction, compute_metrics,
                          prepare_image, restore_image, setup_environment, train_model)

ROOT = Path(__file__).resolve().parent


def boundary_jumps(sigmas, patch_size=8):
    """Mean |adjacent difference| across patch seams, per channel, in sigma units."""
    s = sigmas.detach().cpu().numpy()[0]
    h, w, _ = s.shape
    ys, xs = np.arange(patch_size, h, patch_size), np.arange(patch_size, w, patch_size)
    edges = []
    if len(ys):
        edges.append(np.abs(s[ys] - s[ys - 1]).reshape(-1, 3))
    if len(xs):
        edges.append(np.abs(s[:, xs] - s[:, xs - 1]).reshape(-1, 3))
    values = np.concatenate(edges).mean(axis=0) if edges else np.zeros(3)
    return dict(zip(('sigma_x', 'sigma_y', 'sigma_r'), map(float, values)))


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def new_model(config,
              strength,
              device,
              edge_aware=False,
              edge_sensitivity=12.0):
    if isinstance(strength, (list, tuple)):
        return DenoisingPipeline(
            num_stages=2,
            patch_size=config['patch_size'],
            sigma_stage_strengths=strength,
            edge_aware_sigma=edge_aware,
            edge_sensitivity=edge_sensitivity
        ).to(device)

    return DenoisingPipeline(
        num_stages=2,
        patch_size=config['patch_size'],
        sigma_smoothing=strength,
        edge_aware_sigma=edge_aware,
        edge_sensitivity=edge_sensitivity
    ).to(device)


##def train_one(noisy, config, strength, device):
def train_one(noisy,
              config,
              strength,
              device,
              edge_aware=False,
              edge_sensitivity=12.0
              ):
    # Reset before construction AND lazy initialization on the first loss call.
    setup_environment(config['seed'])
    ##model = new_model(config, strength, device)
    model = new_model(config,
                      strength,
                      device,
                      edge_aware=edge_aware,
                      edge_sensitivity=edge_sensitivity
                      )
    optimizer = AdamW(model.parameters(), lr=config['lr'], weight_decay=0.01)
    scheduler = OneCycleLR(optimizer, max_lr=config['lr'],
                           epochs=config['epochs'], steps_per_epoch=1)
    loss = LossFunction(device, lambda_=config['lambda'])
    sync(device)
    start = time.perf_counter()
    train_model(model, noisy, loss, optimizer, scheduler, epochs=config['epochs'])
    sync(device)
    return model, time.perf_counter() - start


def infer(model, noisy, device):
    model.eval()
    sync(device)
    start = time.perf_counter()
    with torch.no_grad():
        output, sigmas = model(noisy, return_sigmas=True)
    sync(device)
    elapsed = time.perf_counter() - start
    if not torch.isfinite(output).all() or output.shape != noisy.shape:
        raise RuntimeError('Invalid denoised output')
    if any(not torch.isfinite(s).all() or not (s > 0).all() for s in sigmas):
        raise RuntimeError('Invalid sigma map')
    return restore_image(output), sigmas, elapsed


def figures(clean, noisy, results, outdir):
    base = results['original']
    smooth = results['smooth']
    edge = results.get('edge_aware')

    # CT image comparison
    if edge is None:
        fig, axes = plt.subplots(
            1, 4,
            figsize=(16, 5),
            constrained_layout=True
        )

        titles = [
            'Original',
            'Noisy',
            'Filter2Noise',
            'Filter2Noise +\nSmooth Sigma Maps'
        ]

        images = [
            clean,
            noisy,
            base['image'],
            smooth['image']
        ]

        measures = [
            None,
            (
                base['metrics']['psnr_noisy'],
                base['metrics']['ssim_noisy']
            ),
            (
                base['metrics']['psnr_denoised'],
                base['metrics']['ssim_denoised']
            ),
            (
                smooth['metrics']['psnr_denoised'],
                smooth['metrics']['ssim_denoised']
            )
        ]

    else:
        fig, axes = plt.subplots(
            1, 5,
            figsize=(20, 5),
            constrained_layout=True
        )

        titles = [
            'Original',
            'Noisy',
            'Filter2Noise',
            'Smooth Sigma Maps',
            'Edge-Aware Smooth Sigma Maps'
        ]

        images = [
            clean,
            noisy,
            base['image'],
            smooth['image'],
            edge['image']
        ]

        measures = [
            None,
            (
                base['metrics']['psnr_noisy'],
                base['metrics']['ssim_noisy']
            ),
            (
                base['metrics']['psnr_denoised'],
                base['metrics']['ssim_denoised']
            ),
            (
                smooth['metrics']['psnr_denoised'],
                smooth['metrics']['ssim_denoised']
            ),
            (
                edge['metrics']['psnr_denoised'],
                edge['metrics']['ssim_denoised']
            )
        ]

    for ax, title, img, metric in zip(
        axes,
        titles,
        images,
        measures
    ):
        ax.imshow(
            img,
            cmap='gray',
            vmin=0,
            vmax=1,
            interpolation='nearest'
        )

        if metric:
            title += (
                f'\nPSNR {metric[0]:.3f} dB | '
                f'SSIM {metric[1]:.5f}'
            )

        ax.set_title(title, fontsize=10)
        ax.axis('off')

    fig.savefig(
        outdir / 'comparison_ct.png',
        dpi=250,
        bbox_inches='tight'
    )

    # Sigma-map comparison
    if edge is None:
        maps = [
            base['sigmas'][0],
            smooth['sigmas'][0],
            base['sigmas'][1],
            smooth['sigmas'][1]
        ]

        rows = [
            'Original — Stage 1',
            'Extended — Stage 1',
            'Original — Stage 2',
            'Extended — Stage 2'
        ]

    else:
        maps = [
            base['sigmas'][0],
            smooth['sigmas'][0],
            edge['sigmas'][0],
            base['sigmas'][1],
            smooth['sigmas'][1],
            edge['sigmas'][1]
        ]

        rows = [
            'Original — Stage 1',
            'Smooth — Stage 1',
            'Edge-Aware — Stage 1',
            'Original — Stage 2',
            'Smooth — Stage 2',
            'Edge-Aware — Stage 2'
        ]

    arrays = [
        sigma.detach().cpu().numpy()[0]
        for sigma in maps
    ]

    fig, axes = plt.subplots(
        len(arrays),
        3,
        figsize=(12, 2.5 * len(arrays)),
        constrained_layout=True
    )

    for col, name in enumerate(
        ['Sigma X', 'Sigma Y', 'Sigma R']
    ):
        low = min(
            array[..., col].min()
            for array in arrays
        )

        high = max(
            array[..., col].max()
            for array in arrays
        )

        for row, array in enumerate(arrays):
            im = axes[row, col].imshow(
                array[..., col],
                cmap='viridis',
                vmin=low,
                vmax=high,
                interpolation='nearest'
            )

            axes[row, col].set_title(
                f'{rows[row]}\n{name}',
                fontsize=10
            )

            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])

            bar = fig.colorbar(
                im,
                ax=axes[row, col],
                shrink=0.8
            )

            bar.ax.tick_params(labelsize=8)

    fig.savefig(
        outdir / 'comparison_sigmas.png',
        dpi=250,
        bbox_inches='tight'
    )

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['train', 'demo'])
    parser.add_argument('--variant', choices=['smooth', 'all'], default='all',
                        help='smooth: baseline + Smooth Sigma; all: also Edge-Aware (default)')
    parser.add_argument('--output', type=Path, default=ROOT / 'smooth_sigma_results')
    parser.add_argument('--data-dir', type=Path, default=ROOT)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--strength', type=float, default=1.0)
    parser.add_argument('--edge-sensitivity',
                        type=float,
                        default=12.0
                        )
    parser.add_argument('--sigma-strengths', type=float, nargs=6,
                        help='Override strength: stage 1 X Y R, then stage 2 X Y R')
    parser.add_argument('--seed', type=int, default=77)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--no-show', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.strength <= 1 or args.threads < 1:
        parser.error('epochs/threads must be positive and strength must be in [0,1]')
    if args.edge_sensitivity <= 0:
        parser.error('Edge sensitivity must be positive')
    if args.sigma_strengths and not all(0 <= v <= 1 for v in args.sigma_strengths):
        parser.error('All sigma strengths must be in [0,1]')
    strength_setting = [args.sigma_strengths[:3], args.sigma_strengths[3:]] if args.sigma_strengths else args.strength
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; use --device cpu')
    outdir = args.output.resolve()
    if args.command == 'train' and outdir.exists() and any(outdir.iterdir()):
        parser.error('Output directory is not empty; choose a new --output to preserve runs')
    experiments = [('original', 0.0, False), ('smooth', strength_setting, False)]
    if args.variant == 'all':
        experiments.append(('edge_aware', strength_setting, True))
    if args.command == 'demo':
        missing = [f'{name}.pt' for name, _, _ in experiments
                   if not (outdir / f'{name}.pt').is_file()]
        if missing:
            parser.error(f"Missing saved models in {outdir}: {', '.join(missing)}. "
                         f"Train --variant {args.variant} in a new --output directory, "
                         "or select --output with the saved models. "
                         "Use --variant smooth if only comparing baseline and Smooth Sigma Maps.")
    outdir.mkdir(parents=True, exist_ok=True)
    noisy_path = args.data_dir / 'noisy.npy'
    noisy_np = np.load(noisy_path)
    if noisy_np.ndim != 2 or any(n % 16 for n in noisy_np.shape):
        parser.error('Expected grayscale image with dimensions divisible by 16')
    if not np.isfinite(noisy_np).all() or noisy_np.min() < 0 or noisy_np.max() > 1:
        parser.error('Input must be finite and normalized to [0,1]')
    noisy = prepare_image(noisy_np, device)
    config = {'epochs': args.epochs, 'seed': args.seed, 'lr': 0.001, 'lambda': 400,
              'patch_size': 8, 'stages': 2, 'strength': strength_setting,
              'noisy_sha256': digest(noisy_path)}
    results = {}
    for name, strength, edge_aware in experiments:
        if args.command == 'train':
            print(f'Training {name}: {config}, strength={strength}', flush=True)
            ##model, train_seconds = train_one(noisy, config, strength, device)
            model, train_seconds = train_one(noisy,
                                             config,
                                             strength,
                                             device,
                                             edge_aware=edge_aware,
                                             edge_sensitivity=args.edge_sensitivity
                                             )
            ##torch.save({'state_dict': model.state_dict(), 'config': config,'strength': strength, 'train_seconds': train_seconds}, outdir / f'{name}.pt')
            torch.save({'state_dict': model.state_dict(),
                        'config': config,
                        'strength': strength,
                        'edge_aware': edge_aware,
                        'edge_sensitivity': args.edge_sensitivity,
                        'train_seconds': train_seconds
                        }, outdir / f'{name}.pt')
        else:
            checkpoint = torch.load(outdir / f'{name}.pt', map_location=device, weights_only=True)
            config = checkpoint['config']
            if config['noisy_sha256'] != digest(noisy_path):
                raise ValueError('Demo must use the same noisy image as training')
            edge_aware = checkpoint.get('edge_aware', edge_aware)
            model = new_model(config, checkpoint['strength'], device,
                              edge_aware=edge_aware,
                              edge_sensitivity=checkpoint.get('edge_sensitivity', 12.0))
            model.load_state_dict(checkpoint['state_dict'])
            train_seconds = checkpoint['train_seconds']
        output, sigmas, inference_seconds = infer(model, noisy, device)
        results[name] = {'image': output,
                         'sigmas': sigmas,
                         'edge_aware': edge_aware,
                         'train_seconds': train_seconds,
                         'inference_seconds': inference_seconds,
                         'boundary_jumps': [boundary_jumps(s, config['patch_size']) for s in sigmas]}
        np.save(outdir / f'{name}_denoised.npy', output)
        np.savez(outdir / f'{name}_sigmas.npz', **{
            f'stage_{i+1}': s.detach().cpu().numpy() for i, s in enumerate(sigmas)})
        del model

    # Clean reference is first loaded here, after both training/inference runs.
    clean = np.load(args.data_dir / 'clean.npy')
    if clean.shape != noisy_np.shape or not np.isfinite(clean).all() or clean.min() < 0 or clean.max() > 1:
        raise ValueError('Reference shape/range must match normalized input')
    for result in results.values():
        result['metrics'] = compute_metrics(clean, noisy_np, result['image'], 1)
        result['metrics']['mse_denoised'] = float(np.mean(
            (clean.astype(np.float64) - result['image']) ** 2))
    metric_names = [
        'psnr_denoised',
        'ssim_denoised',
        'mse_denoised'
    ]

    delta_smooth = {
        key: results['smooth']['metrics'][key] - results['original']['metrics'][key]
        for key in metric_names
    }

    delta_edge = {
        key: results['edge_aware']['metrics'][key] - results['original']['metrics'][key]
        for key in metric_names
    } if 'edge_aware' in results else None

    delta_edge_vs_smooth = {
        key: results['edge_aware']['metrics'][key] - results['smooth']['metrics'][key]
        for key in metric_names
    } if 'edge_aware' in results else None

    report = {'config': config, 'environment': {'python': platform.python_version(),
              'torch': str(torch.__version__), 'device': str(device), 'threads': args.threads},
              'results': {name: {k: v for k, v in result.items() if k not in ['image', 'sigmas']}
                          for name, result in results.items()},
              'delta_smooth_minus_original': delta_smooth}
    if 'edge_aware' in results:
        report['delta_edge_minus_original'] = delta_edge
        report['delta_edge_minus_smooth'] = delta_edge_vs_smooth
    report_path = outdir / ('metrics.json' if args.command == 'train' else 'demo_metrics.json')
    report_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)
    figures(clean, noisy_np, results, outdir)
    if not args.no_show:
        plt.show()
    else:
        plt.close('all')


if __name__ == '__main__':
    main()
