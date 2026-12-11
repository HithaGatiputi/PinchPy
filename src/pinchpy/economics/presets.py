"""Sourced economic reference data: cost correlation, regional tariffs, U values.

Every entry carries a ``source`` and a ``status``:

* ``"verified"``     - value read from a primary / official source during preparation.
* ``"secondary"``    - value read from a secondary compilation that cites a primary
                       source; confirm against the primary before publication.
* ``"unverified"``   - value recalled from the literature or indicative only; MUST be
                       checked against the cited primary source before it is quoted
                       in a paper.

Nothing here is plant-measured data. These are reference values for illustrative
techno-economics; the paper should say so.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

KWH_PER_MMBTU = 293.071
KWH_PER_GJ = 277.778
#: Typical US natural-gas heat content, Mcf -> MMBtu (EIA, ~1.037).
MMBTU_PER_MCF = 1.037

# --------------------------------------------------------------------------- #
# Capital cost correlation (Turton et al., floating-head shell & tube)
# --------------------------------------------------------------------------- #
TURTON_FLOATING_HEAD = {
    "name": "Turton et al. floating-head shell-and-tube (carbon steel)",
    "form": "log10(Cp0) = K1 + K2*log10(A) + K3*log10(A)^2 ; C_BM = Cp0*(B1 + B2*Fm*Fp)*CEPCI_t/CEPCI_0",
    "k1": 4.8306,
    "k2": -0.8509,
    "k3": 0.3187,
    "area_range_m2": (10.0, 1000.0),
    "b1": 1.63,
    "b2": 1.66,
    "cepci_base": 397.0,  # base index of the correlation (year ~2001)
    "source": (
        "R. Turton et al., Analysis, Synthesis and Design of Chemical Processes, "
        "Prentice Hall (Appendix A, Tables A.1 and A.4)."
    ),
    "status": {
        "k1_k2_k3": "secondary (transcribed table; confirm in Table A.1)",
        "b1_b2": "unverified (recalled; confirm in Table A.4)",
        "cepci_base": "unverified (confirm base index in the edition used)",
    },
}

#: Approximate annual CEPCI used to escalate to a target year. Replace with the
#: official Chemical Engineering magazine value before publication.
CEPCI = {2001: 397.0, 2024: 800.0}
CEPCI_STATUS = "unverified (approximate; use the published annual CEPCI)"

# --------------------------------------------------------------------------- #
# Overall heat-transfer coefficients (kW/m2.K) - preliminary sizing values
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class UValue:
    label: str
    low: float
    high: float

    @property
    def mid(self) -> float:
        return round(0.5 * (self.low + self.high), 3)


U_VALUES: Dict[str, UValue] = {
    "water_water": UValue("Water - water (shell & tube)", 0.800, 1.500),
    "light_organic_water": UValue("Light organic - water", 0.350, 0.900),
    "heavy_organic_water": UValue("Heavy organic - water", 0.060, 0.300),
    "gas_gas_low_pressure": UValue("Gas - gas (low pressure)", 0.010, 0.050),
    "gas_gas_high_pressure": UValue("Gas - gas (high pressure)", 0.100, 0.400),
}
U_SOURCE = (
    "Coulson & Richardson, Chemical Engineering Vol. 6, Table 12.1 (typical overall "
    "coefficients; also Perry's Handbook). Preliminary-sizing ranges."
)
U_STATUS = "secondary (read from a compilation citing C&R Vol. 6; confirm in the book)"

# --------------------------------------------------------------------------- #
# Regional utility tariffs
# --------------------------------------------------------------------------- #
BOILER_EFFICIENCY_ASSUMED = 0.85

#: Cooling-water cost, USD/kWh of heat removed (region independent).
#: Turton Table 8.3 lists cooling water at roughly 0.378 USD/GJ (early-2000s basis).
COOLING_WATER_USD_PER_KWH = 0.378 / KWH_PER_GJ
COOLING_WATER_SOURCE = "Turton et al., Table 8.3 (utility costs), ~0.378 USD/GJ"
COOLING_WATER_STATUS = "unverified (recalled; confirm in Table 8.3; early-2000s price basis)"


def _gas_usd_per_kwh_fuel(usd_per_mmbtu: float) -> float:
    return usd_per_mmbtu / KWH_PER_MMBTU


REGION_PRESETS: Dict[str, dict] = {
    "US": {
        "label": "United States (industrial natural gas, 2024)",
        "gas_usd_per_mmbtu": 4.07 / MMBTU_PER_MCF,
        "source": (
            "EIA Natural Gas Annual, average price delivered to industrial consumers, "
            "2024: 4.07 USD/Mcf (nominal)."
        ),
        "status": "verified (EIA); Mcf->MMBtu uses ~1.037 heat content",
        "carbon_price_usd_per_t": 0.0,
        "carbon_note": "No federal carbon price; set manually for scenarios.",
    },
    "India": {
        "label": "India (domestic regulated gas, Dec 2024)",
        "gas_usd_per_mmbtu": 7.29,
        "source": "FIPI Policy & Economic Report, Dec 2024: domestic gas price 7.29 USD/MMBtu.",
        "status": "secondary/indicative (regulated wholesale price, not an industrial tariff)",
        "carbon_price_usd_per_t": 0.0,
        "carbon_note": "No national carbon tax; scenario value only.",
    },
    "EU": {
        "label": "European Union (non-household gas, 2H-2025)",
        "gas_usd_per_mmbtu": 0.0605 * KWH_PER_MMBTU * 1.10,  # EUR/kWh -> USD/MMBtu @1.10 USD/EUR
        "source": (
            "Eurostat, non-household gas price, 10,000-100,000 GJ band, 2H-2025: "
            "EUR 6.05 per 100 kWh; converted at an assumed 1.10 USD/EUR."
        ),
        "status": "unverified (band/tax basis and FX rate need confirming)",
        "carbon_price_usd_per_t": 80.0,
        "carbon_note": "Illustrative EU-ETS-order value; check current EUA price.",
    },
}


def region_utility_costs(region: str, boiler_efficiency: float = BOILER_EFFICIENCY_ASSUMED) -> dict:
    """Return hot/cold utility costs (USD per kWh of delivered heat) for a region.

    Hot utility = fuel price per kWh of fuel / boiler efficiency.
    """
    if region not in REGION_PRESETS:
        raise KeyError(f"Unknown region {region!r}; choose from {sorted(REGION_PRESETS)}")
    p = REGION_PRESETS[region]
    fuel_kwh = _gas_usd_per_kwh_fuel(p["gas_usd_per_mmbtu"])
    return {
        "hot_utility_usd_per_kwh": fuel_kwh / boiler_efficiency,
        "cold_utility_usd_per_kwh": COOLING_WATER_USD_PER_KWH,
        "carbon_price_usd_per_t": p["carbon_price_usd_per_t"],
        "provenance": {
            "hot_utility": {"source": p["source"], "status": p["status"],
                            "boiler_efficiency": boiler_efficiency},
            "cold_utility": {"source": COOLING_WATER_SOURCE, "status": COOLING_WATER_STATUS},
        },
    }
