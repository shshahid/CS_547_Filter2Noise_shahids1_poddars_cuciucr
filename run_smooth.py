"""Run the saved baseline and Smooth Sigma Maps comparison."""
import subprocess
import sys
from pathlib import Path

if __name__ == '__main__':
    raise SystemExit(subprocess.call([
        sys.executable, str(Path(__file__).with_name('compare_smooth_sigmas.py')),
        'demo', '--variant', 'smooth', *sys.argv[1:]]))
