"""
EcoMap - Stream Fix
Fixes stderr/stdout issues in the QGIS Python environment.
"""
import sys
import io

def fix_qgis_streams():
    if sys.stderr is None:
        sys.stderr = io.StringIO()
    if sys.stdout is None:
        sys.stdout = io.StringIO()

fix_qgis_streams()
