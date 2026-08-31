"""
Processing provider for EcoMap
"""
from qgis.core import QgsProcessingProvider
from qgis.PyQt.QtGui import QIcon
import os

from .algorithms.ecosystem_potential_algorithm import EcosystemPotentialAlgorithm
from .algorithms.density_analysis_algorithm import DensityAnalysisAlgorithm
from .algorithms.similar_areas_prediction_algorithm import SimilarAreasPredictionAlgorithm


class EcoMapProvider(QgsProcessingProvider):

    def id(self):
        return 'ecomap'

    def name(self):
        return 'EcoMap'

    def longName(self):
        return 'Ecosystem Service Use Intensity Analyzer (CICES v5.1)'

    def loadAlgorithms(self):
        self.addAlgorithm(EcosystemPotentialAlgorithm())
        self.addAlgorithm(DensityAnalysisAlgorithm())
        self.addAlgorithm(SimilarAreasPredictionAlgorithm())
