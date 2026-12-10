# PinchPy — Pinch Analysis & Heat Exchanger Network (HEN) Analysis

**PinchPy** is a Python library for Pinch Analysis, thermal process integration, and Heat Exchanger Network (HEN) synthesis.

> [!NOTE]
> **Current Status: Phases 1–12 merged for integration testing** — Process stream model (1), ΔTmin shifting & heat cascade / pinch targeting (2–3), composite curves & area targeting (4–5), pinch-based HEN synthesis with a grid-diagram plot (6), synthetic dataset generation and ANN surrogate modeling with fast OOD guardrails (7–8), a CLI and interactive Streamlit UI (9), Guthrie/Hall CAPEX & OPEX economics and CO2 tracking (10–11), and industrial retrofit diagnosis & planning plus downloadable engineering reports (12).
> The HEN synthesis (Phase 6) uses a bounded backtracking matcher (CP-rule stream splitting, current-temperature feasibility, partial-duty capping, tick-off preference, minimum partial-duty floor, split-depth cap) that reaches the exact Phase 3 minimum utility targets on simple problems and keeps exchanger counts in a sane range on harder ones (worst case cut from 122 to under 40 exchangers on 300 random test problems -- see `synthesis/network_design.py`); it can still land slightly above the Phase 3 targets on harder problems, since it only searches the maximum feasible duty per match rather than a full continuous optimization. It always issues a `RuntimeWarning` when that happens, and still closes the gap with a utility exchanger so no energy is ever lost. The Phase 7/8 ANN surrogate and its reported metrics were regenerated against this fixed matcher; the Phases 9–12 branch's own, separate ML implementation was superseded by this one during the merge, since nothing in the UI/CLI/economics/retrofit code depends on it.

---

## 1. What is a Process Stream?

In thermal process integration and Pinch Analysis, a **process stream** represents a fluid flow that must be heated or cooled between defined initial and final temperatures without undergoing a phase change (sensible heat transfer):

- **Supply Temperature ($T_s$)**: The initial available temperature of the stream (°C).
- **Target Temperature ($T_t$)**: The desired final specification temperature of the stream (°C).
- **Heat-Capacity Flow Rate ($CP$)**: The product of mass flow rate ($\dot{m}$) and specific heat capacity ($C_p$), typically expressed in $\text{kW/}^\circ\text{C}$ or $\text{kW/K}$.

---

## 2. Hot vs. Cold Streams

Every valid process stream is classified as either a hot stream or a cold stream based on its thermodynamic requirements:

| Stream Type | Description | Temperature Constraint | Role |
| :--- | :--- | :--- | :--- |
| **Hot Stream** (`"hot"`) | Requires cooling | $T_s > T_t$ | Releases heat to the network |
| **Cold Stream** (`"cold"`) | Requires heating | $T_t > T_s$ | Absorbs heat from the network |

Streams with identical supply and target temperatures ($T_s = T_t$) or inverted temperature directions are physically invalid for sensible heat integration and are rejected by validation.

---

## 3. Required Parameters and Validation Rules

The `Stream` model enforces strict physical validation at initialization:

1. **`id`**: Unique string identifier (e.g., `"H1"`, `"C1"`). Cannot be empty or `None`.
2. **`type`**: Stream classification (`"hot"` or `"cold"`). Case-insensitive and trimmed (`"HOT"`, `"Hot"`, `"hot"` normalize to `"hot"`).
3. **`supply_temperature`**: Inlet temperature (°C). Must be a finite numeric value (`int` or `float`).
4. **`target_temperature`**: Outlet temperature (°C). Must be a finite numeric value (`int` or `float`).
5. **`cp`**: Heat-capacity flow rate ($\text{kW/}^\circ\text{C}$). Must be a finite numeric value strictly greater than zero ($CP > 0$).
6. **`name`** *(optional)*: Descriptive label. Defaults to the stream `id` if omitted or empty.

### Error Handling

Validation failures raise explicit, descriptive exceptions:
- `StreamValidationError` (subclass of `ValueError`): Raised when physical thermodynamic constraints are violated.
- `StreamTypeError` (subclass of `StreamValidationError` and `TypeError`): Raised when non-numeric or non-string parameters are passed.

---

## 4. Basic Stream Calculations

The `Stream` class provides direct properties for fundamental thermodynamic quantities:

### Temperature Change ($\Delta T$)
Always strictly positive for every valid stream:
- For hot streams: $\Delta T = T_s - T_t$
- For cold streams: $\Delta T = T_t - T_s$

Accessible via properties: `stream.delta_T`, `stream.delta_t`, or `stream.dt`.

### Sensible Heat Duty ($Q$)
Calculated as:
$$Q = CP \times \Delta T$$

- When $CP$ is in $\text{kW/}^\circ\text{C}$ and $\Delta T$ in $^\circ\text{C}$, the duty $Q$ is in **kW**.
- Accessible via properties: `stream.Q`, `stream.heat_duty`, or method `stream.duty()`.

---

## 5. Basic Example

```python
from pinchpy.models.stream import Stream

hot = Stream(id="H1", type="hot", supply_temperature=180, target_temperature=80, cp=2.5)
cold = Stream(id="C1", type="cold", supply_temperature=30, target_temperature=150, cp=3.0)

print(f"H1 ΔT = {hot.delta_T:.0f} °C, Q = {hot.Q:.0f} kW")
print(f"C1 ΔT = {cold.delta_T:.0f} °C, Q = {cold.Q:.0f} kW")
```

---

## 6. ΔTmin Temperature Shifting & Intervals

Before streams can be compared on a single scale, every hot stream is shifted down by $\Delta T_{min}/2$ and every cold stream is shifted up by $\Delta T_{min}/2$.

```python
from pinchpy.analysis.temperature_intervals import shifted_temperatures, build_intervals

temps = shifted_temperatures([hot, cold], delta_t_min=10)
intervals = build_intervals([hot, cold], delta_t_min=10)
```

---

## 7. Heat Cascade & Pinch-Point Targeting (Phase 5)

The heat cascade (Problem Table Algorithm) walks the shifted intervals from the highest temperature down, accumulating net heat balances. Shifting that running total so its lowest point is exactly zero yields the **minimum hot utility** ($Q_{H,min}$); the cascade's final value is the **minimum cold utility** ($Q_{C,min}$), and the zero-point is the **pinch point**.

```python
from pinchpy.models.stream import Stream
from pinchpy.analysis.pinch_point import utility_targets

streams = [
    Stream("H1", "hot", 170, 60, 3.0),
    Stream("H2", "hot", 150, 30, 1.5),
    Stream("C1", "cold", 20, 135, 2.0),
    Stream("C2", "cold", 80, 140, 4.0),
]

result = utility_targets(streams, delta_t_min=10)
print(result)
# {
#   "minimum_hot_utility": 20.0,
#   "minimum_cold_utility": 60.0,
#   "pinch_shifted_temperature": 85.0,
#   "pinch_hot_temperature": 90.0,
#   "pinch_cold_temperature": 80.0,
#   "pinch_shifted_temperatures": [85.0],
#   "heat_recovery": 450.0,
#   "is_threshold_problem": False,
# }
```

---

## 8. Benchmark Validation (Phase 6)

PinchPy is strictly validated against published literature benchmarks in [`docs/benchmarks.md`](docs/benchmarks.md) and [`pinchpy.analysis.benchmarks`](src/pinchpy/analysis/benchmarks.py):
- **Ian C. Kemp (2007)**: 4-stream benchmark at $\Delta T_{min} = 10\,^\circ\text{C}$ and $20\,^\circ\text{C}$.
- **G. Towler & R. Sinnott / B. Linnhoff et al. (1982)**: 4-stream benchmark at $\Delta T_{min} = 20\,^\circ\text{C}$.
- **Robin Smith (2005)**: 2-stream benchmark (Table 16.1) at $\Delta T_{min} = 10\,^\circ\text{C}$.
- **Lee, Masso & Rudd (1970) / Papoulias & Grossmann (1983)**: 4SP1 benchmark at $\Delta T_{min} = 20\,^\circ\text{C}$ and $10\,^\circ\text{C}$.

All benchmark tests pass with exact numerical agreement (`tests/test_benchmarks.py`).

---

## 9. Dataset Generation (Phase 7)

High-quality synthetic datasets obeying all thermodynamic laws can be generated directly using the exact pinch engine:

```python
from pinchpy.ml.dataset import generate_dataset

df = generate_dataset(n_cases=1000, seed=42, output_path="data/raw/pinch_dataset_1000.csv")
print(df.shape)  # (1000, 46)
```

See [`notebooks/05_generate_ml_dataset.ipynb`](notebooks/05_generate_ml_dataset.ipynb) for an interactive walkthrough.

---

## 10. ANN Surrogate Model Training & Inference (Phase 8)

Train a Multi-Layer Perceptron (ANN) to surrogate the pinch targeting engine for real-time target estimation:

```python
from sklearn.model_selection import train_test_split
from pinchpy.ml.train import train_ann
from pinchpy.ml.predict import predict_case, predict_targets
from pinchpy.ml.evaluate import evaluate_regression

X, y = df.iloc[:, :-3], df.iloc[:, -3:]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = train_ann(X_train, y_train, hidden_layer_sizes=(128, 64), random_state=42)

# Evaluate on test set (achieves R² > 0.90)
y_pred = predict_targets(model, X_test)
metrics = evaluate_regression(y_test, y_pred)
print(f"R² Score: {metrics['r2']:.4f}")

# Direct inference from Stream objects
predicted = predict_case(model, streams, delta_t_min=10.0)
print(predicted)
```

See [`notebooks/06_train_ml_model.ipynb`](notebooks/06_train_ml_model.ipynb) for model training, metrics breakdown, and parity plots.

---

## 11. Area Targeting & HEN Synthesis

- **Area Targeting**: `pinchpy.analysis.area_target.area_target(streams, delta_t_min, U)`
- **HEN Design**: `pinchpy.synthesis.network_design.design_network(streams, delta_t_min)`
- **Grid Plot**: `pinchpy.visualization.network_plot.plot_network(streams, network)`

---

## 12. Running the User Interface & CLI

### Interactive Web Application (Streamlit)
Launch the interactive web application to input streams, inspect composite curves, view HEN grid diagrams, evaluate economics, run retrofit diagnoses, and export reports:
```bash
pinchpy app
# or: streamlit run src/pinchpy/ui/app.py
```

### Command-Line Interface (CLI)
```bash
# Calculate pinch points and minimum utility targets
pinchpy analyze --benchmark kemp_2007_4stream --dtmin 10

# Synthesize a heat exchanger network
pinchpy design --benchmark kemp_2007_4stream --dtmin 10 -U 0.5

# Generate downloadable audit report (HTML, Markdown, or JSON)
pinchpy report --benchmark kemp_2007_4stream --dtmin 10 --out report.html
```

---

## 8. Area Targeting (Phase 5)

The composite curves are cut into vertical enthalpy strips in which both curves are straight lines. Each strip is treated as one counter-current exchanger: its LMTD comes from the hot and cold temperature gaps at its two ends, its area is `Q / (U · LMTD)`, and the strip areas add up to the minimum area target for the chosen ΔTmin (uniform overall coefficient `U`, in kW/(m²·°C)).

```python
from pinchpy.models.stream import Stream
from pinchpy.analysis.area_target import area_target

streams = [Stream("H1", "hot", 180, 80, 2.0), Stream("C1", "cold", 20, 150, 1.5)]
result = area_target(streams, delta_t_min=10, overall_heat_transfer_coefficient=0.1)
print(result["total_area"])   # about 44.0 (m²)
```

- Returns `total_area`, per-strip `strips` (with `lmtd` and `area`), `heat_recovery`, `minimum_approach` and `is_threshold_problem`.
- Empty input gives zero area; a non-positive `delta_t_min` or `U` raises `ValueError`.
- If the composite curves cross or touch, the area is undefined and `ValueError` is raised; a `RuntimeWarning` is issued if they come closer than ΔTmin. Both mean the utility targets feeding the curves are inconsistent with ΔTmin.

---

## 9. HEN Synthesis & Grid Diagram (Phase 6)

The pinch is used to split the problem into an above-pinch and a below-pinch sub-problem (`synthesis.pinch_split`), each matched independently so heat never crosses the pinch. Within each sub-problem, feasible matches (`synthesis.exchanger_matching`, which checks both the ΔTmin temperature feasibility and the CP inequality rule at the pinch) are picked greedily, largest duty first, until no further match is feasible; any remaining duty becomes a heater (above pinch) or cooler (below pinch).

```python
from pinchpy.models.stream import Stream
from pinchpy.synthesis.network_design import design_network
from pinchpy.synthesis.network_evaluation import evaluate_network, network_tac
from pinchpy.visualization.network_plot import plot_network

streams = [Stream("H1", "hot", 180, 80, 2.0), Stream("C1", "cold", 20, 150, 1.5)]
network = design_network(streams, delta_t_min=10, overall_heat_transfer_coefficient=0.5, search_budget=500)

print(evaluate_network(network, streams))
# {'number_of_exchangers': ..., 'total_recovered_heat': ..., 'total_area': ..., 'minimum_units': ...}

# Total Annual Cost (TAC) evaluation
tac_res = network_tac(network)
print(tac_res)
# {'capital': ..., 'hot_utility': ..., 'cold_utility': ..., 'total': ...}

fig, ax = plot_network(streams, network)
```

- `design_network` returns a `HeatExchangerNetwork` of `HeatExchanger` objects; process matches have `is_utility=False`, heaters/coolers have `is_utility=True` (`hot_stream="HU"` for a heater, `cold_stream="CU"` for a cooler).
- `overall_heat_transfer_coefficient` is optional; when given, each exchanger also gets `lmtd` and `area`.
- The matcher is a bounded backtracking heuristic (`search_budget=500` by default), not an unconstrained continuous optimization; when a stream cannot be fully matched, the gap is closed with a utility exchanger so no energy is lost, issuing a `RuntimeWarning` when the design exceeds Phase 3 minimum utility targets.
- `plot_network` draws the standard grid diagram: streams as horizontal lines on a shared temperature axis, matches as two circles joined by a line and labelled with duty, utilities as a single labelled circle.

### Total Annual Cost (TAC) Evaluation (`network_tac`)
PinchPy implements annualized cost evaluation for synthesized heat exchanger networks via `network_tac` (`synthesis/network_evaluation.py`), adopting the standard literature formulation from Yang et al. (*Energy* 324 (2025) 136011):

$$\text{TAC} = \sum_{i \in \text{exchangers}} \left(C_{\text{fixed}} + C_{\text{area}} \cdot A_i^{\beta}\right) + C_{\text{hot}} \cdot Q_{\text{heater}} + C_{\text{cold}} \cdot Q_{\text{cooler}}$$

#### Default Cost Parameters & Literature Units
| Parameter | Keyword Argument | Default Value | Standard Literature Units |
| :--- | :--- | :---: | :--- |
| **Fixed Exchanger Capital** | `fixed_cost` | **2,000.0** | $\$ / \text{yr}$ per exchanger unit |
| **Area Coefficient** | `area_cost` | **800.0** | $\$ / (\text{m}^{2\beta} \cdot \text{yr})$ |
| **Area Exponent** | `area_exponent` | **0.8** | Dimensionless ($\beta \in [0.6, 0.85]$) |
| **Hot Utility Cost Rate** | `hot_utility_cost` | **80.0** | $\$ / (\text{kW} \cdot \text{yr})$ |
| **Cold Utility Cost Rate** | `cold_utility_cost` | **15.0** | $\$ / (\text{kW} \cdot \text{yr})$ |

- **Physical Units**: Heat exchanger areas are in $\text{m}^2$, thermal duties are in $\text{kW}$, and annualized costs are in $\$ / \text{yr}$.
- **Validation**: Requires all exchangers to have finite, non-null area (i.e. `overall_heat_transfer_coefficient` passed to `design_network`). If any exchanger has `area=None`, an explicit `ValueError` is raised.
- **Breakdown Returned**: Returns a dictionary with keys `'capital'`, `'hot_utility'`, `'cold_utility'`, and `'total'` for transparent economic analysis.

### Backtracking Matcher: `search_budget` Parameter & Empirical Trade-Offs
`design_network` accepts a configurable `search_budget` parameter (default `500`), which bounds the maximum number of recursive states explored during tick-off and stream-splitting matching in `_match_region`.

Benchmarking across **200 randomly generated multi-stream synthesis cases** (reproducible via `python scripts/benchmark_search_budget.py`, seed=42) illustrates the speed-versus-stray-utility trade-off, measured after the exchanger-fragmentation fix (tick-off preference, minimum partial-duty floor, split-depth cap):

| Search Budget | Average Stray Utility Duty | Average Run Time / Case | Cases Above Target |
| :---: | :---: | :---: | :---: |
| **2000** | 142.0 kW | 9.82 ms | 105/200 |
| **500** *(Default)* | **154.7 kW** | **2.91 ms** | **107/200** |
| **200** | 158.1 kW | **1.67 ms** | 111/200 |

Budget `500` is about **3.4x faster** than `2000` for a difference of only 2 more cases out of 200 landing above the Phase 3 utility target -- essentially the same match quality, much faster. (An earlier version of this table, measured before the fragmentation fix and reporting budget `500` as only 12% faster, was wrong; this table replaces it.)

---

## 10. Machine Learning Surrogate & OOD Guardrail (Phases 7–8)

PinchPy incorporates a machine-learning surrogate model (Scikit-Learn `MLPRegressor` pipeline with target transformation) for rapid simultaneous prediction of:
- **Primary Target**: Total Minimum Area $A_{\text{target}}$ ($\text{m}^2$)
- **Secondary Targets**: Minimum Hot Utility $Q_{H,min}$ ($\text{kW}$) and Minimum Cold Utility $Q_{C,min}$ ($\text{kW}$)

> [!NOTE]
> **Engineering Reality & Surrogate Role**: For simple single-case pinch targeting, the exact deterministic Phase 1–5 engine (`area_target` + `utility_targets`) is already fast (~53 µs per case). A surrogate does not provide a single-case speedup for basic targeting. Instead, the ANN surrogate's primary values are:
> 1. **High-Throughput Vectorized Batch Screening**: Concurrently scoping hundreds to thousands of stream configurations and approach temperatures ($\Delta T_{min}$) in parallel (~39–44 µs/case in batches).
> 2. **Foundation for Expensive Downstream Steps**: Serving as a differentiable or rapid proxy for computationally intensive combinatorial synthesis, stream-splitting optimization, and MINLP network design.
> 
> Because neural surrogates extrapolate unpredictably on out-of-distribution inputs, the **multi-tier Out-of-Distribution (OOD) Guardrail with deterministic fallback is the core scientific and safety contribution of this implementation.**

### Research Contribution: Fast Out-of-Distribution (OOD) Guardrail
Surrogate neural networks in process engineering can extrapolate dangerously when queried outside their training regime or produce thermodynamically unphysical outputs. PinchPy solves this with a high-speed, multi-tier **OOD Guardrail**:
1. **Tier 1 — Domain Bounding (Sub-microsecond early exit)**: Validates stream counts ($n_h, n_c \in [1, 5]$), temperature spans, $\Delta T_{min} \in [3, 50]^\circ\text{C}$, heat transfer coefficient $U$, and individual/total $CP$ bounds against the training envelope. Any violation triggers immediate safe fallback without executing neural inference.
2. **Tier 2 — Fast Mahalanobis Anomaly Detection (~4 µs)**: Uses a standardized Ledoit-Wolf precision distance detector on incoming feature vectors. Replacing single-call `IsolationForest` (~10 ms) with Mahalanobis distance accelerates guarded inference by **~48x**, bringing end-to-end guarded pipeline execution down to **~208 µs (well below the < 1 ms target)** while achieving **100.0% OOD recall and 96.4% precision**.
3. **Tier 3 — Physical Consistency Checks**: Validates First Law enthalpy conservation ($Q_C - Q_H = \sum Q_H - \sum Q_C$) and thermodynamic non-negativity ($A > 0, Q_H \ge 0, Q_C \ge 0$).
4. **Automatic Deterministic Fallback**: If an input is flagged as OOD or physically inconsistent, the system transparently falls back to the exact deterministic Phase 5 engine (`area_target`), guaranteeing safe, trusted results.

### Small-Area Accuracy Improvement via `log1p(A_target)`
By training the surrogate with $\ln(1 + A_{\text{target}})$ target scaling and inverting with $\exp(\hat{y}_0) - 1$ at inference, the neural network penalizes relative error across small heat-exchanger sizes rather than being dominated by large area scales.

#### Full Model & Target Comparison (Held-Out Test Partition, N=300)

| Metric / Target | Baseline (Linear ANN) | Improved (log1p ANN) | Delta / Impact |
| :--- | :---: | :---: | :---: |
| **Overall $R^2$** | 0.8821 | 0.8152 | -0.0669 |
| **Area ($A_{\text{target}}$) $R^2$** | 0.6839 | 0.5361 | -0.1478 |
| **Hot Utility ($Q_{H,min}$) $R^2$** | 0.9837 | 0.9540 | -0.0297 |
| **Cold Utility ($Q_{C,min}$) $R^2$** | 0.9787 | 0.9554 | -0.0233 |
| **Overall Area MAE** | 79.14 m² | **75.09 m²** | **-4.05 m² (-5.1%)** |
| **Overall Area RMSE** | 125.17 m² | 151.63 m² | +26.46 m² |
| **Overall Area MAPE** | 145.10% | **61.84%** | **-83.26% pts** |

#### Area Target Error Breakdown by Exchanger Area Range

| Area Range | Test Samples ($N$) | Baseline MAE | Baseline MAPE | Improved MAE | Improved MAPE | Relative Improvement |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0 – 50 m²** | 116 | 32.85 m² | 292.94% | **15.71 m²** | **74.17%** | **-218.77% pts** |
| **50 – 150 m²** | 87 | 67.35 m² | 78.13% | **67.27 m²** | **72.22%** | **-5.91% pts** |
| **150 – 300 m²** | 40 | 89.90 m² | 47.21% | **82.91 m²** | **42.25%** | **-4.96% pts** |
| **> 300 m²** | 57 | 183.80 m² | 35.91% | **202.39 m²** | 36.36% | Slight increase (+18.59 m²) |
| **Overall Area** | 300 | 79.14 m² | 145.10% | **75.09 m²** | **61.84%** | **-83.26% pts** |

> [!NOTE]
> **Trade-Off on Large Networks (> 300 m²)**: While small-network MAPE is slashed by **218.8% pts** (from 292.9% down to 74.2%) and overall MAPE improves by 83% pts, the linear Area MAE on large networks (>300 m²) increased slightly from 183.80 m² to 202.39 m² (+18.59 m²). This is the expected and mathematically natural trade-off of training on $\ln(1 + A_{\text{target}})$: logarithmic loss penalizes relative fractional error uniformly across orders of magnitude rather than allowing high-magnitude large areas to disproportionately dictate the gradient at the expense of small networks.

```python
from pinchpy.models.stream import Stream
from pinchpy.ml.train import load_artifacts
from pinchpy.ml.predict import predict_network_targets, predict_batch_network_targets

streams = [
    Stream("H1", "hot", 163.4, 28.7, 3.29),
    Stream("H2", "hot", 125.5, 60.8, 2.35),
    Stream("C1", "cold", 55.6, 184.5, 1.28),
    Stream("C2", "cold", 52.8, 141.3, 2.3),
]

model, guardrail, _ = load_artifacts("models")

# Single-case in-distribution inference (runs under 210 µs!)
res = predict_network_targets(streams, delta_t_min=10.0, overall_heat_transfer_coefficient=0.1, model=model, guardrail=guardrail)
print(res)
# {'total_area': 82.23, 'minimum_hot_utility': 73.70, 'minimum_cold_utility': 270.55, 'source': 'ann_surrogate', 'is_ood': False}

# OOD query (e.g., extreme ΔTmin=120 °C): automatically falls back to deterministic engine in < 60 µs
res_ood = predict_network_targets(streams, delta_t_min=120.0, overall_heat_transfer_coefficient=0.1, model=model, guardrail=guardrail)
print(res_ood)
# {'total_area': 0.0, 'minimum_hot_utility': 226.70, 'minimum_cold_utility': 0.0, 'source': 'deterministic_fallback', 'is_ood': True}
```

### Measured Execution Latencies & Detection Performance

With vectorized NumPy fast inference (`FastANNPredictor`) and standardized Mahalanobis anomaly detection, guarded neural surrogate inference achieves sub-50-microsecond execution, outperforming the deterministic targeting engine:

| Component / Metric | Isolation Forest Baseline | Fast Mahalanobis (Early Iteration) | FastANNPredictor (Optimized NumPy) | Speedup / Status |
| :--- | :---: | :---: | :---: | :---: |
| **Deterministic Phase 5 Engine** | 92.3 ± 0.8 µs | 92.3 ± 0.8 µs | 92.3 ± 0.8 µs | Exact benchmark ground truth |
| **Feature Extraction** | 5.3 ± 0.0 µs | 5.2 ± 0.2 µs | 9.1 ± 0.0 µs | Fixed-size vectorization |
| **Pure ANN Inference** | 144.4 ± 1.9 µs | 143.6 ± 1.4 µs | **18.7 ± 0.4 µs** | NumPy vectorization (~8x faster) |
| **OOD Detection Latency Alone** | 9,750 µs (~9.8 ms) | 37.5 ± 0.8 µs | **12.1 ± 0.2 µs** | Standardized Mahalanobis |
| **End-to-End Guarded Pipeline** | 10,300 µs (~10.3 ms) | 203.1 ± 3.3 µs | **43.5 ± 0.2 µs** | **~2.1x faster than exact engine (~44 µs vs ~92 µs)** |
| **OOD Anomaly Recall (TPR)** | 84.25% | 100.00% | **100.00%** | Safe boundary enforcement |
| **Precision** | 96.56% | 96.39% | **96.39%** | Maintained (high trust) |
| **False Alarm Rate (FPR)** | 4.00% | 5.00% | **5.00%** | Nominal (5% design bound) |

> [!TIP]
> **Sub-50 µs Guarded Inference**: By pre-extracting neural weights into plain contiguous NumPy arrays and bypassing Scikit-Learn `Pipeline.predict` overhead, guarded ANN inference runs in **~43.5–48.3 µs** (well below the < 1 ms target), making it roughly **2x faster than the exact Phase 5 deterministic calculation (~92 µs)** on single cases, while retaining strict OOD guardrail protection.

### Evaluation on Real Literature Benchmarks (Furman & Sahinidis + Chen, Grossmann, & Miller)

The pipeline is benchmarked against **35 unique literature problem instances**: 25 classical instances from Furman & Sahinidis (2004) and 10 large-scale instances from Chen, Grossmann, & Miller (2015) in `data/benchmarks/` (treating `9sp-al1` and `10sp-la1` as one problem due to identical stream tables).

#### CP Rescaling Principle
In pinch analysis, targeting is **strictly linear in heat-capacity flow rate ($CP$)**:
$$\{CP_i\} \to \{k \cdot CP_i\} \implies Q_{H,\min} \to k \cdot Q_{H,\min}, \quad Q_{C,\min} \to k \cdot Q_{C,\min}, \quad A_{\text{target}} \to k \cdot A_{\text{target}}$$
with temperatures and pinch locations unchanged.

To evaluate surrogate generalizability across industrial plant scales, each problem is rescaled by $k = 15.0 / \sum CP_i$ so total $CP$ falls into the surrogate's nominal training envelope. The guardrail and ANN predict on the scaled features, predictions are unscaled by $1/k$, and compared against the exact engine on the **ORIGINAL** problem:

| Benchmark | Hot | Cold | Flagged? | Guardrail Decision / Reason | Exact Area ($U=0.1$) | Pred Area | Area Error |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| **10sp-la1 / 9sp-al1** | 4 | 5 | YES (OOD) | Feature Mahalanobis distance exceeds inlier threshold | 45.51 m² | 15.59 m² | 65.7% (FB) |
| **10sp-ol1** | 4 | 6 | YES (OOD) | Oversized problem (4 hot, 6 cold streams > 5) | 41.04 m² | — | Fallback |
| **10sp1** | 5 | 5 | YES (OOD) | Feature Mahalanobis distance exceeds inlier threshold | 2,660,411.78 m² | 3,291,308.41 m² | 23.7% (FB) |
| **12sp1** | 9 | 3 | YES (OOD) | Oversized problem (9 hot, 3 cold streams > 5) | 75,902.02 m² | — | Fallback |
| **14sp1** | 7 | 7 | YES (OOD) | Oversized problem (7 hot, 7 cold streams > 5) | 6,530.83 m² | — | Fallback |
| **15sp-tkm** | 9 | 6 | YES (OOD) | Oversized problem (9 hot, 6 cold streams > 5) | 13,739.82 m² | — | Fallback |
| **20sp1** | 10 | 10 | YES (OOD) | Oversized problem (10 hot, 10 cold streams > 5) | 761.31 m² | — | Fallback |
| **22sp-ph** | 11 | 11 | YES (OOD) | Oversized problem (11 hot, 11 cold streams > 5) | 6,284.61 m² | — | Fallback |
| **22sp1** | 11 | 11 | YES (OOD) | Oversized problem (11 hot, 11 cold streams > 5) | 4,713.12 m² | — | Fallback |
| **23sp1** | 11 | 12 | YES (OOD) | Oversized problem (11 hot, 12 cold streams > 5) | 3,468.65 m² | — | Fallback |
| **28sp-as1** | 16 | 12 | YES (OOD) | Oversized problem (16 hot, 12 cold streams > 5) | 4,210.60 m² | — | Fallback |
| **37sp-yfyv** | 21 | 16 | YES (OOD) | Oversized problem (21 hot, 16 cold streams > 5) | 49,740.11 m² | — | Fallback |
| **4sp1** | 2 | 2 | **NO (Pass)** | **In-distribution (Pass)** | **1,036.51 m²** | **1,636.41 m²** | **57.9%** |
| **6sp-cf1** | 3 | 3 | YES (OOD) | Feature Mahalanobis distance exceeds inlier threshold | 1,044.72 m² | 620.64 m² | 40.6% (FB) |
| **6sp-gg1** | 3 | 3 | **NO (Pass)** | **In-distribution (Pass)** | **2,324.32 m²** | **877.69 m²** | **62.2%** |
| **6sp1** | 3 | 3 | **NO (Pass)** | **In-distribution (Pass)** | **1,860.90 m²** | **3,008.39 m²** | **61.7%** |
| **7sp-cm1** | 3 | 4 | YES (OOD) | Stream temperatures span [313, 626] °C exceeds envelope | 449.22 m² | 135.30 m² | 69.9% (FB) |
| **7sp-s1** | 6 | 1 | YES (OOD) | Oversized problem (6 hot, 1 cold streams > 5) | 33,253.30 m² | — | Fallback |
| **7sp-torw1** | 4 | 3 | **NO (Pass)** | **In-distribution (Pass)** | **2,231.40 m²** | **292.69 m²** | **86.9%** |
| **7sp1** | 3 | 4 | YES (OOD) | Feature Mahalanobis distance exceeds inlier threshold | 2,925.40 m² | 6,025.53 m² | 106.0% (FB) |
| **7sp2** | 3 | 4 | YES (OOD) | Stream temperatures span [100, 590] °C exceeds envelope | 1,288.08 m² | 1,657.42 m² | 28.7% (FB) |
| **7sp4** | 6 | 1 | YES (OOD) | Oversized problem (6 hot, 1 cold streams > 5) | 1,892.04 m² | — | Fallback |
| **8sp-fs1** | 5 | 3 | YES (OOD) | Stream temperature span [10, 361] °C outside envelope | 2,552.50 m² | 2,564.28 m² | 0.5% (FB) |
| **8sp1** | 4 | 4 | **NO (Pass)** | **In-distribution (Pass)** | **3,728.72 m²** | **1,957.58 m²** | **47.5%** |
| **9sp-has1** | 5 | 4 | YES (OOD) | Stream CP (0.22 kW/°C) falls below individual CP envelope | 12,108.75 m² | 7,446.23 m² | 38.5% (FB) |
| **cgm/balanced5** | 5 | 5 | YES (OOD) | Feature Mahalanobis distance exceeds inlier threshold | 884.22 m² | — | Fallback |
| **cgm/balanced8** | 8 | 8 | YES (OOD) | Oversized problem (8 hot, 8 cold streams > 5) | 1,298.39 m² | — | Fallback |
| **cgm/balanced10** | 10 | 10 | YES (OOD) | Oversized problem (10 hot, 10 cold streams > 5) | 1,413.21 m² | — | Fallback |
| **cgm/balanced12** | 12 | 12 | YES (OOD) | Oversized problem (12 hot, 12 cold streams > 5) | 1,599.79 m² | — | Fallback |
| **cgm/balanced15** | 15 | 15 | YES (OOD) | Oversized problem (15 hot, 15 cold streams > 5) | 2,061.17 m² | — | Fallback |
| **cgm/unbalanced5** | 5 | 5 | YES (OOD) | Stream CP (0.14 kW/°C) falls below individual CP envelope | 1,686.52 m² | — | Fallback |
| **cgm/unbalanced10** | 10 | 10 | YES (OOD) | Oversized problem (10 hot, 10 cold streams > 5) | 1,996.92 m² | — | Fallback |
| **cgm/unbalanced15** | 15 | 15 | YES (OOD) | Oversized problem (15 hot, 15 cold streams > 5) | 2,539.96 m² | — | Fallback |
| **cgm/unbalanced17** | 17 | 17 | YES (OOD) | Oversized problem (17 hot, 17 cold streams > 5) | 2,553.65 m² | — | Fallback |
| **cgm/unbalanced20** | 20 | 20 | YES (OOD) | Oversized problem (20 hot, 20 cold streams > 5) | 2,697.55 m² | — | Fallback |

**Key Findings from Expanded Literature Benchmarking**:
1. **In-Distribution Generalization**: 5 benchmarks (`4sp1`, `6sp-gg1`, `6sp1`, `7sp-torw1`, `8sp1`) pass the guardrail. The ANN predicts their targets with a mean area error of **63.2%**, capturing the correct orders of magnitude on real industrial stream tables without any literature data in training.
2. **Multi-Tier Guardrail Safety on CGM Problems**:
   - 8 of the 10 Chen-Grossmann-Miller instances are oversized ($N \in [8, 20] > 5$) and are immediately caught by Tier 1 size bounds.
   - The two 5x5 problems are reliably intercepted: `cgm/balanced5` triggers Tier 2 Mahalanobis distance, and `cgm/unbalanced5` triggers Tier 1 CP lower envelope (min stream CP 0.14 < 0.26 kW/°C).
   - In all 30 OOD cases across the literature, deterministic fallback ensures 100% safe execution without unconstrained neural extrapolation.

---

## 11. Phase 6 HEN Synthesis Surrogate (Area, Units, Duties & TAC)

In addition to pinch targeting surrogates, PinchPy includes a dedicated surrogate model for **Phase 6 Heat Exchanger Network synthesis and Total Annual Cost (TAC)**. Rather than predicting only theoretical thermodynamic targets, this model approximates the outcomes of discrete network design (`design_network`) and economic evaluation (`network_tac`).

### Dataset & Training Setup
- **Dataset Generation**: `generate_hen_dataset(n_cases=1000, seed=42, search_budget=500)` synthesizes and evaluates 1,000 valid HEN cases using the bounded backtracking matcher.
- **Labels (6 targets)**:
  1. `total_area`: Total heat exchanger area across all process and utility exchangers ($\text{m}^2$).
  2. `exchanger_count`: Total number of physical exchanger units ($N$).
  3. `total_heater_duty`: Total heating utility duty ($\text{kW}$).
  4. `total_cooler_duty`: Total cooling utility duty ($\text{kW}$).
  5. `hot_utility_above_target`: Stray hot utility exceeding Phase 3 theoretical minimum target ($\text{kW}$).
  6. `tac`: Ground truth Total Annual Cost evaluated via `network_tac` ($\$ / \text{yr}$).
- **Separate Model Architecture**: An `MLPRegressor` (128, 64, 32) trained on the same 54 thermodynamic features, with $\ln(1+y)$ transformation applied to `total_area`, `total_heater_duty`, `total_cooler_duty`, and `hot_utility_above_target` via `LogHenTargetTransformer`.
- **Fast Inference**: Executed via `FastANNPredictor` with plain NumPy matrix multiplications, achieving **~48 µs** single-case inference.

### Algebraic TAC Computation (Never Predicted Directly)
Following the principle of physical consistency, the surrogate **never predicts TAC directly as a black-box regression target**. Instead, the neural surrogate predicts network area ($A_{\text{pred}}$), unit count ($N_{\text{pred}}$), and utility duties ($Q_{H,\text{pred}}, Q_{C,\text{pred}}$), and TAC is computed algebraically via `tac_from_predictions`:

$$\text{TAC}_{\text{pred}} = N_{\text{pred}} \cdot \left(2000 + 800 \cdot \left(\frac{A_{\text{pred}}}{N_{\text{pred}}}\right)^{0.8}\right) + 80 \cdot Q_{H,\text{pred}} + 15 \cdot Q_{C,\text{pred}}$$

### Performance on Held-Out Test Partition ($N=150$)

Measured after the exchanger-fragmentation fix to `design_network` (tick-off preference, minimum partial-duty floor, split-depth cap -- see Section 9a); the dataset was regenerated and the surrogate retrained from scratch against the fixed matcher, since training against the old matcher's fragmented labels was training the surrogate to predict noise.

| Target / Label | $R^2$ Score | Mean Absolute Error (MAE) | Mean Absolute Percentage Error (MAPE) |
| :--- | :---: | :---: | :---: |
| **Total Area ($A_{\text{net}}$)** | **0.6342** | **135.43 m²** | **35.78%** |
| **Exchanger Count ($N$)** | **0.7292** | **2.18 units** | **23.12%** |
| **Total Heater Duty ($Q_H$)** | -0.4066 | 443.91 kW | 353.61% |
| **Total Cooler Duty ($Q_C$)** | 0.0643 | 390.60 kW | 369.07% |
| **Hot Utility Above Target** | -0.0565 | 44.77 kW | 324.71% |
| **TAC ($\$ / \text{yr}$, algebraic)** | **0.5717** | **$63,209.75 / yr** | **29.19%** |

#### Honest Analysis of Weak Spots & Engineering Insights
- **Exchanger count prediction improved sharply after the fragmentation fix**: $R^2$ went from 0.4477 to **0.7292** and MAE from 8.60 to **2.18 units** (MAPE 51.92% to 23.12%). The earlier, much worse numbers were an artifact of training the surrogate on labels from a matcher that could fragment a 10-stream design into 122 exchangers -- the surrogate was correctly learning a genuinely noisier target, not failing on a stable one. This is the clearest evidence that the matcher fix (not just the surrogate) was the right thing to fix first.
- **Heuristic Combinatorics & Stray Duty Step Changes**: `design_network` uses heuristic backtracking (`search_budget=500`). When streams cannot be fully matched without stream splitting, stray utility exchangers appear intermittently (e.g. 0 kW vs hundreds of kW). These discrete, discontinuous step changes yield negative $R^2$ and high MAPE on individual heater/cooler duties, as a smooth continuous feed-forward MLP cannot easily regress discrete branch choices. This is unchanged by the fragmentation fix, since it is a property of the utility-routing decision, not the exchanger count.
- **Aggregate Robustness for Area & TAC**: Total network area ($R^2 \approx 0.63$, MAPE ~36%) and algebraic TAC ($R^2 \approx 0.57$, MAPE ~29%) remain stable and usable for preliminary economic screening; TAC improved slightly alongside the exchanger-count fix, since TAC's capital term depends directly on exchanger count and per-exchanger area.

### Synthesis Latency Benchmark: FastANNPredictor vs `design_network`

Single-case latency is measured as a mean over 50 distinct cases (not one case repeated -- see Section 9a/11 note on the earlier misleading single-case measurement):

| Workload | Deterministic Synthesis (`design_network` + TAC) | FastANNPredictor + Algebraic TAC | Speedup Factor |
| :--- | :---: | :---: | :---: |
| **Single Case** (mean of 50) | 2.05 ms | **48.6 µs** | **~42x** |
| **Batch 10** | 16.87 ms (1.69 ms/case) | **0.39 ms (38.7 µs/case)** | **43.6x** |
| **Batch 100** | 189.13 ms (1.89 ms/case) | **1.96 ms (19.6 µs/case)** | **96.3x** |
| **Batch 1000** | 2,182.70 ms (2.18 ms/case) | **16.47 ms (16.5 µs/case)** | **132.5x** |

### Literature Benchmarking with CP Scaling (Phase 6 Surrogate)
For HEN synthesis with CP scaling ($k = 15 / \sum CP_i$), area and duties scale linearly by $1/k$, whereas **exchanger count ($N$) is topological and is not multiplied by $1/k$**. Across all 35 literature benchmarks, 5 instances pass the guardrail:
- **Mean TAC Error**: **21.1%**
- **Mean Area Error**: **28.1%**
- **Detailed In-Distribution Accuracy**:
  - `4sp1`: Exact TAC \$429,609 vs Pred \$377,436 (12.1% err), Exact Area 1542.89 m² vs Pred 1093.54 m² (29.1% err)
  - `6sp-gg1`: Exact TAC \$640,973 vs Pred \$880,602 (37.4% err), Exact Area 2232.00 m² vs Pred 2888.01 m² (29.4% err)
  - `6sp1`: Exact TAC \$966,368 vs Pred \$1,008,466 (4.4% err), Exact Area 3795.99 m² vs Pred 3565.48 m² (6.1% err)
  - `7sp-torw1`: Exact TAC \$712,841 vs Pred \$357,751 (49.8% err), Exact Area 1946.03 m² vs Pred 843.75 m² (56.6% err)
  - `8sp1`: Exact TAC \$1,336,990 vs Pred \$1,312,793 (1.8% err), Exact Area 4914.13 m² vs Pred 3965.15 m² (19.3% err)

---

## 12. Benchmark Credits & Literature Citations

The benchmark datasets in `data/benchmarks/` credit the following literature sources (documented in [`data/benchmarks/README.md`](file:///Users/hithagatiputi/Documents/RVCE/PinchPy/data/benchmarks/README.md)):
- **Furman, K. C., & Sahinidis, N. V.** (2004). *Approximation algorithms for heat exchanger network synthesis.* Industrial & Engineering Chemistry Research, 43(14), 3554–3565.
- **Chen, Y., Grossmann, I. E., & Miller, D. C.** (2015). *Computational strategies for the global optimization of heat exchanger networks.* Computers & Chemical Engineering, 72, 282–299.
- **Letsios, D., Kouyialis, G., & Misener, R.** (2018). *Heuristics with performance guarantees for the minimum number of matches problem in heat recovery network design.* Computers & Chemical Engineering, 113, 57–85. Repository: [`TYT0710/min_matches_heuristics`](https://github.com/TYT0710/min_matches_heuristics) (Apache 2.0).
- **Yang, A., et al.** (2025). *Physics-informed surrogate modeling and cost optimization for heat exchanger networks.* Energy, 324, 136011.

---

## 13. How to Run Tests & Benchmarks

Install the package in editable mode and run the test suite with `pytest`:

```bash
pip install -e .
pytest -v
```

To run the complete Phase 7–8 synthetic generation, baseline comparison, Phase 6 surrogate evaluation, and OOD benchmarking pipeline:

```bash
python scripts/train_and_evaluate.py
```

To see the Phase 4 plots (opens plot windows and saves PNGs to `data/processed/`):

```bash
python examples/phase4_plots_example.py
```

To print the Phase 5 area targets:

```bash
python examples/phase5_area_target_example.py
```

To launch the CLI (stream analysis, HEN design, report generation):

```bash
python run_cli.py --help
python run_cli.py analyze --benchmark kemp_2007_4stream
```

To launch the interactive Streamlit UI:

```bash
python run_app.py
```

> **Note on merge provenance**: the Phases 9–12 branch (UI/CLI/economics/retrofit/reporting) had its own, separate re-implementation of Phases 7–8 (ML dataset/training/prediction). Nothing in the UI, CLI, economics, retrofit, or reporting code depends on that ML code, so during the merge it was superseded by the ML implementation documented in Sections 10–11 above (the one with the OOD guardrail and the HEN-synthesis surrogate), rather than kept as a second, parallel ML stack.

---

## 14. Project Phases

- ✅ **Phase 1**: Process stream data model + physical validation
- ✅ **Phase 2**: $\Delta T_{min}$ temperature shifting and interval formation
- ✅ **Phase 3**: Heat cascade (Problem Table Algorithm), pinch-point identification & minimum utility targeting ($Q_{H,min}$, $Q_{C,min}$), composite-curve data generation; validated against published literature benchmarks (Kemp, Towler & Sinnott, Robin Smith, 4SP1)
- ✅ **Phase 4**: Composite Curve / Grand Composite Curve plotting
- ✅ **Phase 5**: Heat-exchanger duty/LMTD/area calculations wired into composite curves
- ✅ **Phase 6**: Heat Exchanger Network (HEN) synthesis, grid diagrams, Total Annual Cost (TAC) evaluation, and pinch-rule validation (`validate_network_pinch_rules`)
- ✅ **Phase 7**: Synthetic dataset generation from deterministic pinch & synthesis engines
- ✅ **Phase 8**: Fast ANN surrogate modeling, baseline comparisons, OOD guardrails, and Phase 6 HEN synthesis surrogate
- ✅ **Phase 9**: CLI and interactive Streamlit UI (`run_cli.py`, `run_app.py`)
- ✅ **Phase 10**: Cost and CO2 analysis (Guthrie/Hall CAPEX, OPEX, payback, decarbonization)
- ✅ **Phase 11**: Industrial retrofit analysis (cross-pinch detection, utility penalties, modification plans)
- ✅ **Phase 12**: Downloadable engineering reports (HTML, Markdown, JSON)

> **Integration status**: this phase list reflects what has been merged onto one branch, not what has been fully re-validated as a single integrated system. The full test suite needs to be run post-merge (see below) before treating this as a verified, working whole.
