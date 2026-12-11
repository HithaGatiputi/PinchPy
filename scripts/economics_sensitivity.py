"""Economic sensitivity: payback / NPV vs utility price and CAPEX multipliers.

Usage: python scripts/economics_sensitivity.py [--dtmin 10] [--out results/economics_sensitivity.csv]
Reports ranges (not a single payback) per benchmark case and region preset.
All inputs are reference values from pinchpy.economics.presets (see their status flags).
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pinchpy.analysis.benchmarks import BENCHMARK_CASES
from pinchpy.economics.cost import TurtonCostModel, UtilityCostModel, cost_analysis
from pinchpy.economics.presets import REGION_PRESETS, U_VALUES, region_utility_costs
from pinchpy.synthesis.network_design import design_network

MULTS = (0.5, 0.75, 1.0, 1.5, 2.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dtmin", type=float, default=10.0)
    ap.add_argument("--out", default="results/economics_sensitivity.csv")
    args = ap.parse_args()

    rows = []
    for key, bench in BENCHMARK_CASES.items():
        streams = bench["streams"]
        # Cases are sized with a representative liquid-liquid U; the case-specific
        # fluids are not published for most benchmarks, so this is a stated assumption.
        u = U_VALUES["light_organic_water"].mid
        try:
            network = design_network(streams, args.dtmin, overall_heat_transfer_coefficient=u)
        except Exception as exc:  # pragma: no cover - report and continue
            print(f"skip {key}: {exc}")
            continue
        for region in REGION_PRESETS:
            reg = region_utility_costs(region)
            for um, cm in itertools.product(MULTS, MULTS):
                um_model = UtilityCostModel(
                    hot_utility_unit_cost=reg["hot_utility_usd_per_kwh"] * um,
                    cold_utility_unit_cost=reg["cold_utility_usd_per_kwh"] * um,
                )
                c_model = TurtonCostModel(installation_factor=cm)  # scales CAPEX
                rep = cost_analysis(network=network, streams=streams,
                                    exchanger_cost_model=c_model, utility_cost_model=um_model)
                rows.append({
                    "case": key, "region": region, "utility_price_mult": um, "capex_mult": cm,
                    "capex_usd": rep["installed_capital_cost_usd"],
                    "savings_usd_yr": rep["annual_operating_savings_usd_per_yr"],
                    "payback_yr": rep["simple_payback_years"],
                    "npv_usd": rep["net_present_value_usd"],
                })

    df = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    summ = (
        df.groupby(["case", "region"])
        .agg(payback_base=("payback_yr", lambda s: s[(df.loc[s.index, "utility_price_mult"] == 1.0) & (df.loc[s.index, "capex_mult"] == 1.0)].iloc[0]),
             payback_min=("payback_yr", "min"), payback_max=("payback_yr", "max"))
        .round(2)
    )
    md = out.with_suffix(".md")
    md.write_text("# Payback range (years) over 0.5x-2x utility price and CAPEX\n\n" + summ.to_markdown() + "\n")
    print(summ.to_string())
    print(f"\nWrote {out} and {md}")


if __name__ == "__main__":
    main()
