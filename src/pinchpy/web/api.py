"""JSON-friendly analysis facade used by the HTML front end.

``analyze(payload)`` runs the same engine as the Streamlit app and returns plain
dicts/lists only, so it can be serialised and unit-tested without a server.
"""
from __future__ import annotations

import warnings
from typing import Any, Dict, List

import numpy as np

from ..analysis.benchmarks import BENCHMARK_CASES
from ..analysis.pinch_point import utility_targets
from ..analysis.plot_data import composite_curve_plot_data
from ..economics.cost import ExchangerCostModel, TurtonCostModel, UtilityCostModel, cost_analysis
from ..economics.emissions import FUEL_EMISSION_FACTORS, EmissionsModel, emissions_analysis
from ..economics.presets import (
    CEPCI, CEPCI_STATUS, COOLING_WATER_SOURCE, COOLING_WATER_STATUS, REGION_PRESETS,
    TURTON_FLOATING_HEAD, U_SOURCE, U_STATUS, U_VALUES, region_utility_costs,
)
from ..models.stream import Stream
from ..reporting.report import export_report_html, export_report_json, export_report_markdown, generate_report
from ..retrofit.diagnosis import diagnose_network
from ..retrofit.legacy import build_naive_network
from ..retrofit.recommendations import plan_retrofit
from ..synthesis.network_design import design_network


def _build_network(streams, dtmin, u, scenario: str):
    """Build the network for the requested scenario.

    'optimal' (default) is the Phase 6 pinch-designed network, compliant by
    construction, so it never needs a retrofit. 'legacy' is a deliberately
    pinch-naive network (streams matched in input order, no pinch awareness)
    standing in for "the plant as it already exists" -- this is what the
    Retrofit tab actually has something to diagnose and fix against.
    """
    if scenario == "legacy":
        return build_naive_network(streams, dtmin, overall_heat_transfer_coefficient=u)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return design_network(streams, dtmin, overall_heat_transfer_coefficient=u)


def _plain(obj: Any) -> Any:
    """Recursively convert numpy/tuple/dataclass values to JSON-safe types."""
    if isinstance(obj, dict):
        return {str(k): _plain(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_plain(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and (obj != obj or obj in (float("inf"), float("-inf"))):
        return None
    if hasattr(obj, "__dataclass_fields__"):
        return _plain({k: getattr(obj, k) for k in obj.__dataclass_fields__})
    return obj


def options() -> Dict[str, Any]:
    """Static choices for the front-end controls."""
    return {
        "benchmarks": [
            {"key": k, "title": v["title"], "citation": v["citation"],
             "streams": [_stream_dict(s) for s in v["streams"]]}
            for k, v in BENCHMARK_CASES.items()
        ],
        "regions": [{"key": k, "label": v["label"]} for k, v in REGION_PRESETS.items()],
        "u_values": [{"key": k, "label": u.label, "low": u.low, "high": u.high, "mid": u.mid}
                     for k, u in U_VALUES.items()],
        "fuels": list(FUEL_EMISSION_FACTORS.keys()),
        "cepci_years": sorted(CEPCI.keys(), reverse=True),
    }


def _stream_dict(s: Stream) -> Dict[str, Any]:
    return {"id": s.id, "type": s.type, "supply": s.supply_temperature,
            "target": s.target_temperature, "cp": s.cp, "duty": s.duty()}


def _build_streams(payload: Dict[str, Any]) -> List[Stream]:
    if payload.get("streams"):
        return [Stream(str(r["id"]), str(r["type"]).lower(), float(r["supply"]),
                       float(r["target"]), float(r["cp"])) for r in payload["streams"]]
    key = payload.get("benchmark", "kemp_2007_4stream")
    if key not in BENCHMARK_CASES:
        raise ValueError(f"Unknown benchmark {key!r}")
    return list(BENCHMARK_CASES[key]["streams"])


def _models(payload: Dict[str, Any]):
    region = payload.get("region", "US")
    reg = region_utility_costs(region) if region in REGION_PRESETS else {
        "hot_utility_usd_per_kwh": 0.03, "cold_utility_usd_per_kwh": 0.005,
        "carbon_price_usd_per_t": 50.0, "provenance": {}}
    fm = float(payload.get("material_factor", 1.0))
    if payload.get("cost_model", "turton") == "turton":
        c_model = TurtonCostModel(material_factor=fm,
                                  cepci_target=CEPCI[int(payload.get("cepci_year", 2024))])
    else:
        c_model = ExchangerCostModel(
            a=float(payload.get("cost_a", 10000.0)),
            b=float(payload.get("cost_b", 800.0)),
            c=float(payload.get("cost_c", 0.8)),
            material_factor=fm,
        )
    u_model = UtilityCostModel(
        hot_utility_unit_cost=float(payload.get("hot_cost", reg["hot_utility_usd_per_kwh"])),
        cold_utility_unit_cost=float(payload.get("cold_cost", reg["cold_utility_usd_per_kwh"])),
        annual_operating_hours=float(payload.get("hours", 8000.0)),
        discount_rate=float(payload.get("discount_rate", 0.10)),
        plant_lifetime=int(payload.get("plant_life", 10)),
    )
    e_model = EmissionsModel(
        fuel_type=payload.get("fuel", "natural_gas"),
        hot_utility_efficiency=float(payload.get("boiler_eff", 0.85)),
        carbon_price=float(payload.get("carbon_price", reg["carbon_price_usd_per_t"])),
        annual_operating_hours=float(payload.get("hours", 8000.0)),
    )
    return region, reg, c_model, u_model, e_model


def _provenance(region, reg, c_model) -> List[Dict[str, str]]:
    turton = isinstance(c_model, TurtonCostModel)
    rows = [
        {"item": "Exchanger cost",
         "source": TURTON_FLOATING_HEAD["source"] if turton else "Manual a, b, c (illustrative placeholder)",
         "status": "; ".join(f"{k}: {v}" for k, v in TURTON_FLOATING_HEAD["status"].items()) if turton else "user-defined"},
        {"item": "Cost index (CEPCI)", "source": f"Chemical Engineering CEPCI, base {TURTON_FLOATING_HEAD['cepci_base']:g}", "status": CEPCI_STATUS},
        {"item": "U value", "source": U_SOURCE, "status": U_STATUS},
        {"item": "Cooling water", "source": COOLING_WATER_SOURCE, "status": COOLING_WATER_STATUS},
    ]
    if region in REGION_PRESETS:
        hp = reg["provenance"]["hot_utility"]
        rows.append({"item": "Hot utility (fuel / 0.85 efficiency)", "source": hp["source"], "status": hp["status"]})
    else:
        rows.append({"item": "Hot / cold utility", "source": "Manual entry", "status": "user-defined"})
    return rows


def analyze(payload: Dict[str, Any]) -> Dict[str, Any]:
    streams = _build_streams(payload)
    dtmin = float(payload.get("delta_t_min", 10.0))
    u = float(payload.get("u", 0.625))
    scenario = payload.get("scenario", "optimal")
    region, reg, c_model, u_model, e_model = _models(payload)

    targets = utility_targets(streams, dtmin)
    curves = composite_curve_plot_data(streams, dtmin)
    network = _build_network(streams, dtmin, u, scenario)
    cost = cost_analysis(network=network, streams=streams, exchanger_cost_model=c_model, utility_cost_model=u_model)
    emis = emissions_analysis(network=network, streams=streams, emissions_model=e_model)
    diag = diagnose_network(network, streams, dtmin, overall_heat_transfer_coefficient=u)
    retro = plan_retrofit(existing_network=network, streams=streams, delta_t_min=dtmin,
                          overall_heat_transfer_coefficient=u, exchanger_cost_model=c_model,
                          utility_cost_model=u_model, emissions_model=e_model)

    mults = (0.5, 0.75, 1.0, 1.5, 2.0)
    grid = []
    for um in mults:
        row = []
        for cm in mults:
            cmod = (TurtonCostModel(material_factor=c_model.material_factor, cepci_target=c_model.cepci_target,
                                    installation_factor=cm)
                    if isinstance(c_model, TurtonCostModel)
                    else ExchangerCostModel(a=c_model.a, b=c_model.b, c=c_model.c,
                                            material_factor=c_model.material_factor, installation_factor=cm))
            umod = UtilityCostModel(
                hot_utility_unit_cost=u_model.hot_utility_unit_cost * um,
                cold_utility_unit_cost=u_model.cold_utility_unit_cost * um,
                annual_operating_hours=u_model.annual_operating_hours,
                discount_rate=u_model.discount_rate, plant_lifetime=u_model.plant_lifetime)
            row.append(cost_analysis(network=network, streams=streams, exchanger_cost_model=cmod,
                                     utility_cost_model=umod)["simple_payback_years"])
        grid.append(row)

    extrapolated = []
    if isinstance(c_model, TurtonCostModel):
        extrapolated = [e.name for e in network.exchangers
                        if e.area and not (c_model.area_min <= e.area <= c_model.area_max)]

    result = {
        "streams": [_stream_dict(s) for s in streams],
        "scenario": scenario,
        "delta_t_min": dtmin, "u": u,
        "targets": {
            "qh_min": targets["minimum_hot_utility"], "qc_min": targets["minimum_cold_utility"],
            "pinch_hot": targets["pinch_hot_temperature"], "pinch_cold": targets["pinch_cold_temperature"],
            "heat_recovery": curves["heat_recovery"],
        },
        "curves": {"hot": curves["hot_curve"], "cold": curves["cold_curve"],
                   "pinch_points": curves["pinch_points"]},
        "network": [{
            "name": e.name, "hot": e.hot_stream, "cold": e.cold_stream, "duty": e.duty,
            "area": e.area, "is_utility": e.is_utility,
            "hot_in": e.hot_inlet, "hot_out": e.hot_outlet, "cold_in": e.cold_inlet, "cold_out": e.cold_outlet,
        } for e in network.exchangers],
        "economics": {k: cost[k] for k in (
            "installed_capital_cost_usd", "annual_operating_cost_usd_per_yr", "annual_operating_savings_usd_per_yr",
            "simple_payback_years", "net_present_value_usd", "total_annualized_cost_usd_per_yr",
            "hot_utility_duty_kw", "cold_utility_duty_kw", "total_area_m2", "number_of_units")},
        "assumptions": cost["assumptions"],
        "provenance": _provenance(region, reg, c_model),
        "extrapolated_units": extrapolated,
        "sensitivity": {"multipliers": list(mults), "payback_years": grid},
        "emissions": {k: emis[k] for k in (
            "actual_annual_co2_tonnes", "annual_co2_reduction_tonnes", "co2_reduction_percentage",
            "annual_carbon_cost_savings_usd")},
        "retrofit": {
            "is_pinch_compliant": diag["is_pinch_compliant"],
            "violations": [{"type": v.violation_type, "unit": v.exchanger_name, "text": v.recommendation}
                           for v in diag["violations"]],
            "modifications": [{"action": m.action, "unit": m.unit_name, "text": m.description,
                               "cost": m.estimated_cost_usd} for m in retro.modifications],
            "energy_savings_kw": retro.energy_savings_kw, "energy_savings_percent": retro.energy_savings_percent,
            "annual_cost_savings_usd": retro.annual_cost_savings_usd,
            "capex_usd": retro.estimated_retrofit_capex_usd,
        },
    }
    return _plain(result)


def report(payload: Dict[str, Any], fmt: str) -> tuple[str, str, str]:
    """Return (body, mime, filename) for an exported report."""
    streams = _build_streams(payload)
    dtmin = float(payload.get("delta_t_min", 10.0))
    u = float(payload.get("u", 0.625))
    scenario = payload.get("scenario", "optimal")
    _, _, c_model, u_model, e_model = _models(payload)
    network = _build_network(streams, dtmin, u, scenario)
    full = generate_report(streams=streams, delta_t_min=dtmin, overall_heat_transfer_coefficient=u,
                           network=network, exchanger_cost_model=c_model, utility_cost_model=u_model,
                           emissions_model=e_model)
    if fmt == "html":
        return export_report_html(full), "text/html", "pinchpy_report.html"
    if fmt == "md":
        return export_report_markdown(full), "text/markdown", "pinchpy_report.md"
    if fmt == "json":
        return export_report_json(full), "application/json", "pinchpy_report.json"
    raise ValueError(f"Unknown report format {fmt!r}")


# ---------------------------------------------------------------------------
# ANN surrogate + OOD guardrail (Phases 7-8), surfaced for the web front end.
# Loaded once and cached at module scope; if no trained models are present
# (models/ not generated yet), surrogate() reports that cleanly instead of
# raising, so the rest of the UI keeps working.
# ---------------------------------------------------------------------------
_ANN_CACHE: Dict[str, Any] = {}


def _load_ann_once() -> Dict[str, Any]:
    if _ANN_CACHE:
        return _ANN_CACHE
    from pathlib import Path
    import pickle

    from ..ml.guardrail import OODGuardrail
    from ..ml.train import load_artifacts

    cache: Dict[str, Any] = {
        "pinch_model": None, "pinch_guardrail": None, "pinch_error": None,
        "hen_model": None, "hen_guardrail": None, "hen_error": None,
    }
    try:
        cache["pinch_model"], cache["pinch_guardrail"], _ = load_artifacts("models")
    except Exception as err:
        cache["pinch_error"] = f"{type(err).__name__}: {err}"
    try:
        with open(Path("models") / "hen_ann_model.pkl", "rb") as f:
            cache["hen_model"] = pickle.load(f)
        guardrail_path = Path("models") / "hen_ood_guardrail.pkl"
        if guardrail_path.exists():
            cache["hen_guardrail"] = OODGuardrail.load(guardrail_path)
    except Exception as err:
        cache["hen_error"] = f"{type(err).__name__}: {err}"
    _ANN_CACHE.update(cache)
    return _ANN_CACHE


def surrogate(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Compare the ANN surrogate (with OOD guardrail) against the exact engine.

    ``payload`` takes the same stream/benchmark keys as ``analyze``, plus an
    optional ``ann_delta_t_min`` used only for this surrogate query -- letting
    the front end probe the guardrail (e.g. an extreme ΔTmin) without
    disturbing the main analysis shown in the other tabs.
    """
    import time

    from ..ml.predict import predict_hen_network_targets, predict_network_targets

    streams = _build_streams(payload)
    dtmin = float(payload.get("delta_t_min", 10.0))
    ann_dtmin = float(payload.get("ann_delta_t_min", dtmin))
    u = float(payload.get("u", 0.625))

    cache = _load_ann_once()
    result: Dict[str, Any] = {"ann_delta_t_min": ann_dtmin, "u": u}

    if cache["pinch_guardrail"] is not None:
        result["pinch_envelope"] = {
            "dtmin": list(cache["pinch_guardrail"].dtmin_range),
            "u": list(cache["pinch_guardrail"].u_range),
        }

    if cache["pinch_error"]:
        result["pinch"] = {"error": cache["pinch_error"]}
    else:
        t0 = time.perf_counter()
        pinch_res = predict_network_targets(
            streams, delta_t_min=ann_dtmin, overall_heat_transfer_coefficient=u,
            model=cache["pinch_model"], guardrail=cache["pinch_guardrail"], auto_fallback=True,
        )
        pinch_latency_us = (time.perf_counter() - t0) * 1e6

        t0 = time.perf_counter()
        exact = utility_targets(streams, ann_dtmin)
        exact_latency_us = (time.perf_counter() - t0) * 1e6

        result["pinch"] = {
            "source": pinch_res["source"],
            "is_ood": pinch_res["is_ood"],
            "fallback_reason": pinch_res["fallback_reason"],
            "ann": {
                "hot_utility": pinch_res["minimum_hot_utility"],
                "cold_utility": pinch_res["minimum_cold_utility"],
                "area": pinch_res["total_area"],
                "latency_us": pinch_latency_us,
            },
            "exact": {
                "hot_utility": exact["minimum_hot_utility"],
                "cold_utility": exact["minimum_cold_utility"],
                "latency_us": exact_latency_us,
            },
        }

    if cache["hen_error"]:
        result["hen"] = {"error": cache["hen_error"]}
    else:
        t0 = time.perf_counter()
        hen_res = predict_hen_network_targets(
            streams, delta_t_min=ann_dtmin, overall_heat_transfer_coefficient=u,
            model=cache["hen_model"], guardrail=cache["hen_guardrail"], auto_fallback=True,
        )
        hen_latency_us = (time.perf_counter() - t0) * 1e6
        result["hen"] = {
            "source": hen_res["source"],
            "is_ood": hen_res["is_ood"],
            "fallback_reason": hen_res["fallback_reason"],
            "ann": {
                "exchanger_count": hen_res["exchanger_count"],
                "total_area": hen_res["total_area"],
                "tac": hen_res["tac"],
                "latency_us": hen_latency_us,
            },
        }

    return _plain(result)
