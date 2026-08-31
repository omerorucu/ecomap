"""
EcoMap - QGIS plugin for mapping recreational ecosystem service use intensity.

Author : Omer K. Orucu - Suleyman Demirel University
License: GNU GPL v2
"""
__version__ = '1.0.0'

try:
    from .stream_fix import fix_qgis_streams
    fix_qgis_streams()
except Exception:
    pass


def classFactory(iface):
    from .ecomap_plugin import EcoMapPlugin
    return EcoMapPlugin(iface)
