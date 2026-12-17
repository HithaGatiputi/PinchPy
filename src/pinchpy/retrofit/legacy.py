"""Synthesizes a deliberately pinch-naive "legacy" network for retrofit demos.

Real existing plants are often built without pinch analysis: streams get
matched in whatever order was convenient (e.g. equipment layout, construction
sequence), with no regard for the pinch or the CP-inequality rule. This
usually creates cross-pinch matches and/or misplaced utilities, both of which
waste utility that correct placement would avoid.

``build_naive_network`` reproduces that "match in stream order, full duty,
no pinch awareness" mistake on purpose. It exists purely so the Retrofit tab
has a believable *non-compliant* network to diagnose and fix -- the network
from ``design_network`` (Phase 6) is pinch-compliant by construction and
therefore never needs a retrofit, so demonstrating the retrofit feature
needs a second, intentionally-naive example to compare against.
"""

from __future__ import annotations

from typing import List, Optional

from ..calculations.area import required_area
from ..calculations.lmtd import lmtd
from ..models.exchanger import HeatExchanger
from ..models.network import HeatExchangerNetwork
from ..models.stream import Stream

_TOLERANCE = 1e-9


class _State:
    __slots__ = ("stream", "remaining", "current_temperature")

    def __init__(self, stream: Stream):
        self.stream = stream
        self.remaining = stream.duty()
        self.current_temperature = stream.supply_temperature

    @property
    def done(self) -> bool:
        return self.remaining <= _TOLERANCE


def build_naive_network(
    streams: List[Stream],
    delta_t_min: float,
    overall_heat_transfer_coefficient: Optional[float] = None,
) -> HeatExchangerNetwork:
    """Match hot and cold streams in input order, ignoring the pinch entirely.

    Each hot stream is matched against cold streams in the order given,
    transferring as much duty as the simple ΔTmin approach allows (no pinch
    splitting, no CP-inequality rule), until the hot stream is exhausted.
    Any duty left unmatched becomes a utility exchanger. This commonly
    produces matches that cross the pinch, which is exactly the kind of
    mistake pinch-based retrofit diagnosis is meant to catch.
    """
    hot_states = [_State(s) for s in streams if s.type == "hot"]
    cold_states = [_State(s) for s in streams if s.type == "cold"]
    exchangers: List[HeatExchanger] = []
    counter = 0

    for hot in hot_states:
        for cold in cold_states:
            if hot.done:
                break
            if cold.done:
                continue
            if hot.current_temperature < cold.current_temperature + delta_t_min - 1e-6:
                continue
            duty = min(hot.remaining, cold.remaining)
            hot_outlet = hot.current_temperature - duty / hot.stream.cp
            cold_outlet = cold.current_temperature + duty / cold.stream.cp
            delta_t_hot_end = hot.current_temperature - cold_outlet
            delta_t_cold_end = hot_outlet - cold.current_temperature
            if min(delta_t_hot_end, delta_t_cold_end) < delta_t_min - 1e-6:
                continue

            counter += 1
            mean_difference = lmtd(delta_t_hot_end, delta_t_cold_end)
            area = (
                required_area(duty, overall_heat_transfer_coefficient, mean_difference)
                if overall_heat_transfer_coefficient
                else None
            )
            exchangers.append(HeatExchanger(
                name=f"L{counter}",
                hot_stream=hot.stream.id,
                cold_stream=cold.stream.id,
                duty=duty,
                delta_t_min=delta_t_min,
                overall_heat_transfer_coefficient=overall_heat_transfer_coefficient,
                lmtd=mean_difference,
                area=area,
                hot_inlet=hot.current_temperature,
                hot_outlet=hot_outlet,
                cold_inlet=cold.current_temperature,
                cold_outlet=cold_outlet,
                is_utility=False,
            ))
            hot.remaining -= duty
            hot.current_temperature = hot_outlet
            cold.remaining -= duty
            cold.current_temperature = cold_outlet

    for hot in hot_states:
        if hot.done:
            continue
        counter += 1
        duty = hot.remaining
        mean_difference = max(hot.current_temperature - hot.stream.target_temperature, delta_t_min)
        area = (
            required_area(duty, overall_heat_transfer_coefficient, mean_difference)
            if overall_heat_transfer_coefficient
            else None
        )
        exchangers.append(HeatExchanger(
            name=f"CU{counter}", hot_stream=hot.stream.id, cold_stream="CU", duty=duty,
            delta_t_min=delta_t_min, overall_heat_transfer_coefficient=overall_heat_transfer_coefficient,
            lmtd=mean_difference, area=area, is_utility=True,
        ))

    for cold in cold_states:
        if cold.done:
            continue
        counter += 1
        duty = cold.remaining
        mean_difference = max(cold.stream.target_temperature - cold.current_temperature, delta_t_min)
        area = (
            required_area(duty, overall_heat_transfer_coefficient, mean_difference)
            if overall_heat_transfer_coefficient
            else None
        )
        exchangers.append(HeatExchanger(
            name=f"HU{counter}", hot_stream="HU", cold_stream=cold.stream.id, duty=duty,
            delta_t_min=delta_t_min, overall_heat_transfer_coefficient=overall_heat_transfer_coefficient,
            lmtd=mean_difference, area=area, is_utility=True,
        ))

    return HeatExchangerNetwork(exchangers=exchangers)
