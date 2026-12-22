"""Build the paper: numbers, figures, then paper/build/main.pdf.

    python paper/build.py        (or: make paper)

Needs Tectonic (https://tectonic-typesetting.github.io), on PATH or in .tools/. The first run downloads TeX packages.
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    for step in ('make_numbers.py', 'make_figures.py'):
        subprocess.run([sys.executable, HERE / step], check=True)
    exe = shutil.which('tectonic') or next((HERE.parent / '.tools').glob('tectonic*'), None)
    if exe is None:
        sys.exit('Tectonic not found: put it on PATH or in .tools/')
    out = HERE / 'build'
    out.mkdir(exist_ok=True)
    subprocess.run([exe, '--keep-logs', '--outdir', out, HERE / 'main.tex'], check=True)
    log = (out / 'main.log').read_text(encoding='utf8', errors='replace')
    pages = re.search(r'Output written on .*?\((\d+) pages?', log, re.S)
    bad = re.findall(r'undefined (?:references|citations)|Citation .*? undefined|Overfull \\hbox \(\d{2,}.*', log)
    print(f'{out / "main.pdf"}: {pages.group(1) if pages else "?"} pages (GRSL limit 5)')
    print('\n'.join(['warnings:', *bad]) if bad else 'no undefined references, no overfull lines over 10 pt')


if __name__ == '__main__':
    main()
