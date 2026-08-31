"""
Ecosystem Service Supply-Demand Framework
==========================================
Addresses the conceptual confusion identified in the evaluation:
  "Actual Use is being modelled but labelled as 'potential'."

Aligns terminology with established frameworks:
  - CICES v5.1  (Common International Classification of Ecosystem Services)
  - TEEB        (The Economics of Ecosystems and Biodiversity)
  - MA (2005)   (Millennium Ecosystem Assessment)

References
----------
Haines-Young & Potschin (2018). Common International Classification of
    Ecosystem Services (CICES) V5.1 Guidance Note.

TEEB (2010). The Economics of Ecosystems and Biodiversity: Ecological
    and Economic Foundations. Earthscan, London.

Millennium Ecosystem Assessment (2005). Ecosystems and Human Well-being:
    Synthesis. Island Press, Washington DC.

Villamagna et al. (2013). Capacity, pressure, demand, and flow: A conceptual
    framework for analyzing ecosystem service provision and delivery.
    Ecological Complexity, 15, 114-121.
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# CICES Section Hierarchy
# --------------------------------------------------------------------------- #

class CICESSection(Enum):
    """CICES v5.1 Main Sections"""
    PROVISIONING = "Provisioning"
    REGULATION_MAINTENANCE = "Regulation & Maintenance"
    CULTURAL = "Cultural"


class CICESDivision(Enum):
    """CICES v5.1 Sub-sections (selected)"""
    # Provisioning
    NUTRITION = "Nutrition"
    MATERIALS = "Materials"
    ENERGY = "Energy"
    # Regulation & Maintenance
    MEDIATION_OF_WASTE = "Mediation of Waste & Hazardous Substances"
    MEDIATION_OF_FLOWS = "Mediation of Flows"
    PHYSICAL_ENVIRONMENT = "Maintenance of Physical, Chemical, Biological Conditions"
    # Cultural
    PHYSICAL_INTELLECTUAL = "Physical and Intellectual Interactions"
    SPIRITUAL_SYMBOLIC = "Spiritual, Symbolic and Other Interactions"


# --------------------------------------------------------------------------- #
# Ecosystem Service Components
# --------------------------------------------------------------------------- #

@dataclass
class EcosystemServiceComponent:
    """
    Ecosystem service components per Villamagna et al. (2013) framework.

    Attributes
    ----------
    capacity   : Maximum flow the ecosystem can provide (biophysical potential)
    pressure   : Human pressure (demand / use intensity)
    demand     : Sosyo-ekonomik talep
    flow       : Realised use (actual use)
    """
    capacity: float = 0.0   # Biophysical potential (the plugin's 'potential' map)
    pressure: float = 0.0   # User intensity (KDE output)
    demand: float = 0.0     # Sosyo-ekonomik talep
    flow: float = 0.0       # Actual use amount

    def supply_demand_ratio(self) -> Optional[float]:
        """
        Supply-demand ratio.
        > 1 : Under-used
        < 1 : Over-exploited
        """
        if self.demand == 0:
            return None
        return self.capacity / self.demand

    def utilization_rate(self) -> Optional[float]:
        """Fraction of capacity being used."""
        if self.capacity == 0:
            return None
        return self.flow / self.capacity


@dataclass
class ActivityESMapping:
    """Mapping between a recreational activity and an ecosystem service."""
    activity_code: str
    activity_name_tr: str
    activity_name_en: str
    cices_section: CICESSection
    cices_division: CICESDivision
    cices_group: str
    service_type: str                    # e.g. "Recreation & Ecotourism"
    intensity_weight: float = 1.0        # 1–5 scale (1=low, 5=high impact)
    is_consumptive: bool = False         # Consumptive? (e.g. fishing)
    references: List[str] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# CICES'e Uygun Aktivite-Hizmet Tablosu
# --------------------------------------------------------------------------- #

ACTIVITY_ES_TABLE: Dict[str, ActivityESMapping] = {
    "hiking": ActivityESMapping(
        activity_code="hiking",
        activity_name_tr="Hiking",
        activity_name_en="Hiking / Trekking",
        cices_section=CICESSection.CULTURAL,
        cices_division=CICESDivision.PHYSICAL_INTELLECTUAL,
        cices_group="Physical and experiential interactions with natural environments",
        service_type="Recreation & Physical Activity",
        intensity_weight=2.0,
        is_consumptive=False,
        references=["Millennium Ecosystem Assessment, 2005", "CICES v5.1, Group 8.1"]
    ),
    "camping": ActivityESMapping(
        activity_code="camping",
        activity_name_tr="Kamp",
        activity_name_en="Camping",
        cices_section=CICESSection.CULTURAL,
        cices_division=CICESDivision.PHYSICAL_INTELLECTUAL,
        cices_group="Physical and experiential interactions with natural environments",
        service_type="Recreation & Tourism",
        intensity_weight=3.0,
        is_consumptive=False,
        references=["TEEB, 2010", "CICES v5.1, Group 8.1"]
    ),
    "picnic": ActivityESMapping(
        activity_code="picnic",
        activity_name_tr="Piknik",
        activity_name_en="Picnic",
        cices_section=CICESSection.CULTURAL,
        cices_division=CICESDivision.PHYSICAL_INTELLECTUAL,
        cices_group="Physical and experiential interactions with natural environments",
        service_type="Recreation & Social Interaction",
        intensity_weight=1.5,
        is_consumptive=False,
        references=["CICES v5.1, Group 8.1"]
    ),
    "fishing": ActivityESMapping(
        activity_code="fishing",
        activity_name_tr="Fishing",
        activity_name_en="Fishing (Recreational)",
        cices_section=CICESSection.CULTURAL,
        cices_division=CICESDivision.PHYSICAL_INTELLECTUAL,
        cices_group="Physical and experiential interactions with natural environments",
        service_type="Recreation & Provisioning (consumptive)",
        intensity_weight=3.5,
        is_consumptive=True,
        references=["MEA, 2005; also links to Provisioning → Nutrition"]
    ),
    "wildlife_watching": ActivityESMapping(
        activity_code="wildlife_watching",
        activity_name_tr="Wildlife Watching",
        activity_name_en="Wildlife / Bird Watching",
        cices_section=CICESSection.CULTURAL,
        cices_division=CICESDivision.SPIRITUAL_SYMBOLIC,
        cices_group="Spiritual, symbolic, and other interactions",
        service_type="Ecotourism & Existence Value",
        intensity_weight=2.0,
        is_consumptive=False,
        references=["CICES v5.1, Group 8.2"]
    ),
    "mountain_biking": ActivityESMapping(
        activity_code="mountain_biking",
        activity_name_tr="Mountain Biking",
        activity_name_en="Mountain Biking",
        cices_section=CICESSection.CULTURAL,
        cices_division=CICESDivision.PHYSICAL_INTELLECTUAL,
        cices_group="Physical and experiential interactions with natural environments",
        service_type="Recreation & Sport",
        intensity_weight=3.0,
        is_consumptive=False,
        references=["CICES v5.1, Group 8.1"]
    ),
    "photography": ActivityESMapping(
        activity_code="photography",
        activity_name_tr="Photography",
        activity_name_en="Nature Photography",
        cices_section=CICESSection.CULTURAL,
        cices_division=CICESDivision.SPIRITUAL_SYMBOLIC,
        cices_group="Intellectual and representative interactions",
        service_type="Cultural Heritage & Aesthetics",
        intensity_weight=1.0,
        is_consumptive=False,
        references=["CICES v5.1, Group 8.2"]
    ),
    "swimming": ActivityESMapping(
        activity_code="swimming",
        activity_name_tr="Swimming",
        activity_name_en="Swimming",
        cices_section=CICESSection.CULTURAL,
        cices_division=CICESDivision.PHYSICAL_INTELLECTUAL,
        cices_group="Physical and experiential interactions with natural environments",
        service_type="Recreation & Physical Activity",
        intensity_weight=2.5,
        is_consumptive=False,
        references=["CICES v5.1, Group 8.1"]
    ),
}


# --------------------------------------------------------------------------- #
# Helper Functions
# --------------------------------------------------------------------------- #

def get_activity_mapping(activity_code: str) -> Optional[ActivityESMapping]:
    """Return the CICES mapping for an activity code."""
    return ACTIVITY_ES_TABLE.get(activity_code.lower().strip())


def get_cices_label(activity_code: str) -> str:
    """Return a human-readable CICES label."""
    mapping = get_activity_mapping(activity_code)
    if mapping is None:
        return "Unknown / Not Classified"
    return (
        f"{mapping.cices_section.value} → "
        f"{mapping.cices_division.value} → "
        f"{mapping.service_type}"
    )


def compute_weighted_target(
    df,
    activity_col: str,
    x_col: str,
    y_col: str,
    radius_m: float = 1000.0,
    target_concept: str = 'actual_use',
    weights_override: Optional[Dict[str, float]] = None
) -> np.ndarray:
    """
    Compute the target variable.

    Separating 'potential' and 'actual use' concepts as per evaluation report critique.

    Parameters
    ----------
    df : pd.DataFrame
    activity_col : str
    x_col, y_col : str
    radius_m : float
        Neighbourhood radius in map units (metres for a projected CRS). This is
        the single parameter that defines the target: the value of a point is
        derived from the other survey points within this radius. It must be
        chosen for the study area (it is exposed in the algorithm dialog), since
        a radius far larger or smaller than the survey spacing collapses the
        target to a near-constant.
    target_concept : 'actual_use' | 'weighted_use'
        'actual_use'   -> number of survey points within the radius (Actual Flow)
        'weighted_use' -> sum of CICES intensity weights within the radius
    weights_override : dict {activity_code: weight}, optional
        Replaces the built-in ACTIVITY_ES_TABLE weights. The built-in values are
        indicative defaults only; a study that uses the weighted target should
        derive its own weights (expert elicitation, AHP/Delphi) and report both
        the protocol and a sensitivity analysis.

    Returns
    -------
    np.ndarray  (n,) - Target variable vector
    """
    from scipy.spatial import cKDTree

    if radius_m <= 0:
        raise ValueError('Neighbourhood radius must be greater than zero.')

    coords = df[[x_col, y_col]].values.astype(float)
    tree = cKDTree(coords)

    if target_concept == 'weighted_use':
        # Pre-compute the per-record weight once instead of re-looking it up for
        # every neighbour of every point.
        override = {str(k).lower().strip(): float(v)
                    for k, v in (weights_override or {}).items()}
        weights = np.array([activity_weight(a, override) for a in df[activity_col]],
                           dtype=float)
    else:
        weights = np.ones(len(coords), dtype=float)

    y = np.empty(len(coords), dtype=float)
    for i, point in enumerate(coords):
        indices = tree.query_ball_point(point, radius_m)
        y[i] = float(weights[indices].sum()) if indices else 0.0

    return y


def activity_weight(activity, override: Optional[Dict[str, float]] = None) -> float:
    """Intensity weight of one activity label, honouring a user-supplied table."""
    key = str(activity).lower().strip()
    if override and key in override:
        return float(override[key])
    mapping = get_activity_mapping(key)
    return float(mapping.intensity_weight) if mapping else 1.0


def load_weights_table(path: str) -> Dict[str, float]:
    """
    Read a user-supplied activity weight table.

    Two columns are expected, with or without a header row:
    ``activity,weight``. Weights supplied this way take precedence over the
    built-in CICES defaults, which exist only as an indicative starting point.
    """
    import csv

    weights: Dict[str, float] = {}
    with open(path, newline='', encoding='utf-8-sig') as fh:
        for row in csv.reader(fh):
            if len(row) < 2:
                continue
            code = str(row[0]).lower().strip()
            if not code or code in ('activity', 'activity_code', 'code'):
                continue
            try:
                weights[code] = float(str(row[1]).strip().replace(',', '.'))
            except ValueError:
                continue
    if not weights:
        raise ValueError('No usable "activity,weight" rows found in the weight table.')
    return weights


def describe_activity_matching(df, activity_col: str,
                               override: Optional[Dict[str, float]] = None) -> dict:
    """
    Report which activity labels could be matched to the CICES table.

    Only the codes in ACTIVITY_ES_TABLE are recognised. Unmatched labels silently
    fall back to weight 1.0, which turns a requested 'weighted use' target into a
    plain point count - so the caller must surface this to the user.
    """
    override = {str(k).lower().strip(): v for k, v in (override or {}).items()}

    def known(label):
        return str(label).lower().strip() in override or get_activity_mapping(label) is not None

    labels = [str(a) for a in pd.unique(df[activity_col].dropna())]
    matched, unmatched = [], []
    for label in labels:
        (matched if known(label) else unmatched).append(label)

    n_records = int(df[activity_col].notna().sum())
    matched_records = int(sum(1 for a in df[activity_col].dropna() if known(a)))
    return {
        'matched': sorted(matched),
        'unmatched': sorted(unmatched),
        'n_records': n_records,
        'n_matched_records': matched_records,
        'pct_matched_records': round(matched_records / n_records * 100, 1) if n_records else 0.0,
        'known_codes': sorted(set(ACTIVITY_ES_TABLE.keys()) | set(override.keys())),
        'weights_source': 'user-supplied table' if override else 'built-in CICES defaults',
    }


def generate_es_summary(df, activity_col: str, language: str = 'tr') -> dict:
    """
    Generate a CICES-compatible ecosystem service summary from an activity series.

    Returns
    -------
    dict: categories, divisions, consumptive_count, non_consumptive_count,
          avg_intensity, references
    """
    categories: Dict[str, int] = {}
    divisions: Dict[str, int] = {}
    references: List[str] = []
    consumptive = 0
    non_consumptive = 0
    intensities: List[float] = []

    for act in df[activity_col].dropna().unique():
        mapping = get_activity_mapping(str(act))
        if mapping is None:
            continue

        section = mapping.cices_section.value
        division = mapping.cices_division.value
        categories[section] = categories.get(section, 0) + 1
        divisions[division] = divisions.get(division, 0) + 1
        intensities.append(mapping.intensity_weight)
        references.extend(mapping.references)
        if mapping.is_consumptive:
            consumptive += 1
        else:
            non_consumptive += 1

    return {
        'cices_sections': categories,
        'cices_divisions': divisions,
        'consumptive_activities': consumptive,
        'non_consumptive_activities': non_consumptive,
        'avg_intensity_weight': float(np.mean(intensities)) if intensities else 0.0,
        'unique_references': list(set(references)),
        'note': (
            "This analysis measures recreational intensity (Actual Flow / Use). "
            "For biophysical capacity estimation (Supply / Potential) use InVEST or "
            "similar tools in combination. "
            "(Villamagna et al., 2013; CICES v5.1)"
        )
    }
