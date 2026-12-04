"""Command line: python -m credaudit notebook.ipynb [script.py ...]
Runs the static pipeline-order check (D3s) on each file and prints the findings."""
import sys
from .core import pipeline_order_source


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__); return 0 if argv else 2
    worst = 0
    for path in argv:
        try:
            src = open(path, encoding='utf-8', errors='replace').read()
        except OSError as e:
            print(f'{path}: cannot read ({e.strerror})'); worst = max(worst, 2); continue
        f = pipeline_order_source(src, filename=path)
        print(f'{path}: {f}')
        worst = max(worst, {'ok': 0, 'warn': 1, 'critical': 2}[f.severity])
    return worst


if __name__ == '__main__':
    sys.exit(main())
