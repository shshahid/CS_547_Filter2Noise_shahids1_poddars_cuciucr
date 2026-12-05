"""Predeclared, noisy-only training sweep; reference evaluation is a separate command."""
import argparse
import csv
import json
import math
from pathlib import Path
import shutil

import matplotlib.pyplot as plt
import numpy as np
import torch

from compare_smooth_sigmas import (ROOT, digest, figures, infer, new_model, train_one)
from filter2noise import compute_metrics, prepare_image

# Freeze these before training. No metric-based selection or early stopping.
PLAN = {
    'all_025': 0.25, 'all_050': 0.5, 'all_075': 0.75,
    'stage1_only': [[1, 1, 1], [0, 0, 0]],
    'stage2_only': [[0, 0, 0], [1, 1, 1]],
    'xy_only': [[1, 1, 0], [1, 1, 0]],
    'r_only': [[0, 0, 1], [0, 0, 1]],
}
# Fixed regions chosen from noisy anatomy, before evaluating new outputs (x,y,size).
ROIS = {'central_tissue_boundary': (180, 220, 96),
        'lung_small_structures': (285, 180, 96),
        'posterior_bone_boundary': (205, 330, 96)}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2), encoding='utf-8')


def jumps(maps):
    values = []
    for s in maps:
        a = s.detach().cpu().numpy()[0].astype(np.float64)
        dy = np.abs(np.diff(a, axis=0))[7::8].reshape(-1, 3)
        dx = np.abs(np.diff(a, axis=1))[:, 7::8].reshape(-1, 3)
        values.append(((dy.sum(0) + dx.sum(0)) / (len(dy) + len(dx))).tolist())
    return np.array(values)


def load_result(path, noisy, config):
    c = torch.load(path, map_location='cpu', weights_only=True)
    for key in ['epochs', 'seed', 'lr', 'lambda', 'patch_size', 'stages', 'noisy_sha256']:
        if c['config'][key] != config[key]:
            raise ValueError(f'Incomparable checkpoint {path}: {key}')
    m = new_model(config, c['strength'], torch.device('cpu'))
    m.load_state_dict(c['state_dict'])
    output, maps, seconds = infer(m, noisy, torch.device('cpu'))
    return {'image': output, 'sigmas': maps, 'inference_seconds': seconds,
            'train_seconds': c['train_seconds'], 'strength': c['strength']}


def roi_figure(clean, noisy, base, extended, path, label):
    fig, axes = plt.subplots(3, 4, figsize=(12, 10), constrained_layout=True)
    for row, (name, (x, y, size)) in enumerate(ROIS.items()):
        for col, (title, image) in enumerate(zip(
                ['Clean reference', 'Noisy', 'Original F2N', label],
                [clean, noisy, base, extended])):
            axes[row, col].imshow(image[y:y+size, x:x+size], cmap='gray', vmin=0,
                                  vmax=1, interpolation='nearest')
            axes[row, col].set_title(title, fontsize=9)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if col == 0:
                axes[row, col].set_ylabel(f'{name}\nx={x}, y={y}, size={size}', fontsize=8)
    fig.savefig(path, dpi=250, bbox_inches='tight')
    plt.close(fig)


def all_roi_figure(clean, results, path):
    panels = [('Clean', clean)] + [(name, item['image']) for name,item in results.items()]
    fig, axes = plt.subplots(3,len(panels),figsize=(30,10),constrained_layout=True)
    for row, (name,(x,y,size)) in enumerate(ROIS.items()):
        for col,(label,array) in enumerate(panels):
            ax=axes[row,col]
            ax.imshow(array[y:y+size,x:x+size],cmap='gray',vmin=0,vmax=1,interpolation='nearest')
            ax.set_title(label,fontsize=10)
            ax.set_xticks([])
            ax.set_yticks([])
            if col==0:
                ax.set_ylabel(name,fontsize=9)
    fig.savefig(path,dpi=150,bbox_inches='tight')
    plt.close(fig)


def train_all(out, source):
    checkpoint = torch.load(source / 'original.pt', map_location='cpu', weights_only=True)
    config = checkpoint['config']
    if config['noisy_sha256'] != digest(ROOT / 'noisy.npy'):
        raise ValueError('Input differs from saved baseline')
    plan = {'configs': PLAN, 'rois': ROIS, 'base_config': config,
            'torch': str(torch.__version__), 'threads': torch.get_num_threads(),
            'source_checkpoints': {n: digest(source / f'{n}.pt') for n in ['original','smooth']},
            'policy': 'No clean-reference access in train; no automatic metric-based selection.'}
    manifest = out / 'plan.json'
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(plan)):
        raise ValueError('Existing experiment plan differs; use a new directory')
    write_json(manifest, plan)
    # Reuse previously completed matching controls instead of retraining them.
    for name, filename in [('baseline','original.pt'), ('all_100','smooth.pt')]:
        d = out / name
        d.mkdir(exist_ok=True)
        target = d / 'smooth.pt'
        if target.exists() and digest(target) != digest(source / filename):
            raise ValueError('Existing control differs')
        if not target.exists():
            shutil.copy2(source / filename, target)
    noisy = prepare_image(np.load(ROOT / 'noisy.npy'), 'cpu')
    for name, strength in PLAN.items():
        d = out / name
        d.mkdir(exist_ok=True)
        if (d / 'smooth.pt').exists():
            c = torch.load(d / 'smooth.pt', weights_only=True)
            if c['strength'] != strength or c['config'] != dict(config, strength=strength):
                raise ValueError(f'Resume mismatch for {name}')
            print(f'Skipping completed {name}', flush=True)
            continue
        current = dict(config, strength=strength)
        print(f'START {name}: strength={strength}', flush=True)
        model, seconds = train_one(noisy, current, strength, torch.device('cpu'))
        torch.save({'state_dict': model.state_dict(), 'config': current,
                    'strength': strength, 'train_seconds': seconds}, d / 'smooth.pt')
        print(f'COMPLETE {name}: {seconds:.2f}s', flush=True)
        del model


def evaluate(out, source):
    manifest = json.loads((out / 'plan.json').read_text())
    if manifest['configs'] != PLAN:
        raise ValueError('Plan changed')
    config = manifest['base_config']
    if digest(ROOT / 'noisy.npy') != config['noisy_sha256']:
        raise ValueError('Noisy input changed since the experiment was declared')
    for name, expected in manifest['source_checkpoints'].items():
        if digest(source / f'{name}.pt') != expected:
            raise ValueError('Source control checkpoint changed')
    names = ['baseline', 'all_100', *PLAN]
    if not all((out / n / 'smooth.pt').exists() for n in names):
        raise ValueError('Finish the whole predeclared sweep before evaluation')
    noisy_np = np.load(ROOT / 'noisy.npy')
    noisy = prepare_image(noisy_np, 'cpu')
    results = {n: load_result(out / n / 'smooth.pt', noisy, config) for n in names}
    for name, expected in {'baseline':0.0,'all_100':1.0,**PLAN}.items():
        if results[name]['strength'] != expected:
            raise ValueError(f'Unexpected saved strength for {name}')
    clean = np.load(ROOT / 'clean.npy')  # Only evaluation uses the reference.
    base = results['baseline']
    baseline_jumps = jumps(base['sigmas'])
    baseline_mse = np.mean((clean.astype(np.float64) - base['image'])**2)
    rows, detail = [], {}
    for name, result in results.items():
        result['metrics'] = compute_metrics(clean, noisy_np, result['image'], 1)
        mse = float(np.mean((clean.astype(np.float64) - result['image'])**2))
        boundary = jumps(result['sigmas'])
        reduction = 100 * (1 - boundary / baseline_jumps)
        row = {'config': name, 'strength': json.dumps(result['strength']),
               'psnr': float(result['metrics']['psnr_denoised']),
               'ssim': float(result['metrics']['ssim_denoised']), 'mse': mse,
               'mse_reduction_percent': 100 * (1 - mse / baseline_mse),
               'train_seconds': result['train_seconds'], 'inference_seconds': result['inference_seconds']}
        for stage in range(2):
            for channel, ch in enumerate(['x','y','r']):
                row[f'jump_s{stage+1}_{ch}'] = float(boundary[stage,channel])
                row[f'reduction_s{stage+1}_{ch}_percent'] = float(reduction[stage,channel])
        rows.append(row)
        detail[name] = {'row': row, 'config': dict(config, strength=result['strength']),
                        'roi_mse': {key: float(np.mean((clean[y:y+s,x:x+s].astype(np.float64)
                                     -result['image'][y:y+s,x:x+s])**2))
                                    for key,(x,y,s) in ROIS.items()}}
        d = out / name
        np.save(d / 'smooth_denoised.npy', result['image'])
        np.savez(d / 'smooth_sigmas.npz', **{f'stage_{i+1}':s.detach().numpy()
                                            for i,s in enumerate(result['sigmas'])})
        # Each directory can be passed to the established two-window demo.
        if not (d / 'original.pt').exists():
            shutil.copy2(source / 'original.pt', d / 'original.pt')
        figures(clean, noisy_np, {'original': base, 'smooth': result}, d)
        plt.close('all')
        roi_figure(clean, noisy_np, base['image'], result['image'], d/'comparison_rois.png', name)
    write_json(out / 'evaluation.json', detail)
    all_roi_figure(clean, results, out/'all_config_rois.png')
    with (out / 'comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    # Fixed-weight diagnostic isolates interpolation from independent retraining.
    c = torch.load(source / 'original.pt', weights_only=True)
    m = new_model(config, 1.0, torch.device('cpu'))
    m.load_state_dict(c['state_dict'])
    fixed_output, fixed_maps, _ = infer(m, noisy, torch.device('cpu'))
    diagnostic = {'fixed_weights_output_mae':float(np.abs(fixed_output-base['image']).mean()),
                  'fixed_weights_output_max_abs':float(np.abs(fixed_output-base['image']).max()),
                  'baseline_patch_map_statistics':[]}
    gy,gx=np.gradient(noisy_np.astype(np.float64))
    magnitude=np.hypot(gx,gy)
    edge=magnitude >= np.quantile(magnitude,0.8)
    flat=magnitude <= np.quantile(magnitude,0.4)
    diagnostic['edge_mask_definition']='Top 20% noisy-image gradient magnitudes; flat = bottom 40%. Not clinical labels.'
    for i, s in enumerate(base['sigmas']):
        a=s.detach().numpy()[0].astype(np.float64)
        changes=np.abs(fixed_maps[i].detach().numpy()[0]-a)
        diagnostic['baseline_patch_map_statistics'].append({
            'mean':a.mean((0,1)).tolist(), 'min':a.min((0,1)).tolist(),
            'max':a.max((0,1)).tolist(), 'std':a.std((0,1)).tolist(),
            'spatial_kernel_size':2*math.ceil(a[...,:2].max())+1,
            'fixed_weights_sigma_change_mean':changes.mean((0,1)).tolist(),
            'change_noisy_high_gradient':changes[edge].mean(0).tolist(),
            'change_noisy_low_gradient':changes[flat].mean(0).tolist()})
    write_json(out/'diagnostics.json',diagnostic)
    fig,axes=plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
    for stage in range(2):
        for channel,name in enumerate(['Sigma X','Sigma Y','Sigma R']):
            ax=axes[stage,channel]
            for label,result in [('Original',base),('Smooth 1.0',results['all_100'])]:
                values=result['sigmas'][stage].detach().numpy()[0,256,128:384,channel]
                ax.plot(np.arange(128,384),values,label=label,linewidth=1)
            ax.set_title(f'Stage {stage+1}: {name}')
            ax.set_xlabel('Column, fixed row 256')
            ax.set_ylabel('Sigma (native units)')
            ax.ticklabel_format(axis='y',useOffset=False)
            ax.legend(fontsize=8)
    fig.savefig(out/'sigma_profiles.png',dpi=220,bbox_inches='tight')
    plt.close(fig)
    print(json.dumps(rows,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['train','evaluate'])
    p.add_argument('--output',type=Path,default=ROOT/'smooth_sigma_optimization')
    p.add_argument('--source',type=Path,default=ROOT/'smooth_sigma_results')
    args=p.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True,exist_ok=True)
    if args.command=='train':
        train_all(args.output,args.source)
    else:
        evaluate(args.output,args.source)


if __name__=='__main__':
    main()
