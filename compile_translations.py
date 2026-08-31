#!/usr/bin/env python3
"""
Translation file compiler for EcoMap
Converts .ts files to .qm files using lrelease.
"""
import os
import subprocess
import sys
import glob
from pathlib import Path


def find_lrelease():
    for cmd in ['lrelease', 'lrelease6', 'lrelease-qt5', 'pyside6-lrelease']:
        try:
            r = subprocess.run([cmd, '-version'], capture_output=True, text=True)
            if r.returncode == 0:
                return cmd
        except FileNotFoundError:
            continue
    if sys.platform == 'win32':
        for pattern in [
            r'C:\Program Files\QGIS*\apps\Qt6\bin\lrelease.exe',
            r'C:\Program Files\QGIS*\apps\Qt5\bin\lrelease.exe',
            r'C:\Program Files\QGIS*\apps\Python*\Scripts\pyside6-lrelease.exe',
            r'C:\OSGeo4W\apps\Qt6\bin\lrelease.exe',
            r'C:\OSGeo4W\apps\Qt5\bin\lrelease.exe',
            r'C:\OSGeo4W64\apps\Qt5\bin\lrelease.exe',
        ]:
            matches = glob.glob(pattern)
            if matches:
                return matches[0]
    return None


def compile_translations(plugin_dir):
    i18n_dir = Path(plugin_dir) / 'i18n'
    if not i18n_dir.exists():
        print(f'ERROR: {i18n_dir} not found')
        return False

    lrelease = find_lrelease()
    if not lrelease:
        print('ERROR: lrelease not found. Install Qt Linguist tools '
              '(e.g. pip install pyside6-essentials, which provides pyside6-lrelease).')
        return False

    ts_files = list(i18n_dir.glob('*.ts'))
    if not ts_files:
        print('WARNING: No .ts files found')
        return False

    ok = err = 0
    for ts in ts_files:
        qm = ts.with_suffix('.qm')
        r = subprocess.run([lrelease, str(ts), '-qm', str(qm)],
                           capture_output=True, text=True)
        if r.returncode == 0:
            print(f'  ✓ {ts.name} → {qm.name}')
            ok += 1
        else:
            print(f'  ✗ {ts.name}: {r.stderr}')
            err += 1

    print(f'\nDone: {ok} succeeded, {err} failed')
    return err == 0


if __name__ == '__main__':
    plugin_dir = Path(__file__).parent
    sys.exit(0 if compile_translations(plugin_dir) else 1)
