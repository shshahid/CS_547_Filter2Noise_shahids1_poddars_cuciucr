"""Run the saved baseline, Smooth Sigma Maps and Edge-Aware comparison."""
import subprocess
import sys
from pathlib import Path

if __name__ == '__main__':
    raise SystemExit(subprocess.call([
        sys.executable, str(Path(__file__).with_name('compare_smooth_sigmas.py')),
        'demo', '--variant', 'all', *sys.argv[1:]]))
