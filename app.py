from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from eis import export, plots
from eis.fitting import (
    CIRCUIT_PRESETS,
    DEFAULT_CIRCUIT,
    CircuitError,
    circuit_parameters,
    default_bounds,
    estimate_initial_guess,
    fit_all,
    fit_sweep,
)
from eis.parsing import drift_tail_indices, load_many, stable_point_indices

# Section 1a
st.set_page_config(page_title="Yiyi's project", layout="wide")

CUSTOM_LABEL = "Custom…"


# Section 1b
@st.cache_data(show_spinner=False)
def parse_files(payload: tuple[tuple[str, bytes], ...]):
    return load_many(payload)


# Section 1c
def _clear_results() -> None:
    st.session_state.pop("results", None)
    st.session_state.pop("fitted_circuit", None)

    st.session_state.pop("bundle", None)


# Section 1d
def _included() -> dict[str, list[int]]:
    return st.session_state.setdefault("included", {})


# Section 1e0
def _auto_excluded(sweeps, enabled: bool) -> dict[str, list[int]]:
    """Per-curve drift-tail exclusions, keyed the same way as manual picks."""
    if not enabled:
        return {}
    auto = {}
    for sweep in sweeps:
        picked = stable_point_indices(sweep)
        if picked is not None:
            auto[sweep.sweep_id] = picked
    return auto


# Section 1e1
def _fit_includes(sweeps, enabled: bool) -> dict[str, list[int]]:
    """Points to fit per curve. A manual box selection overrides the automatic one."""
    return {**_auto_excluded(sweeps, enabled), **_included()}


# Section 1e2
def _selected_indices(selection, measured_trace: int = 0) -> list[int]:
    points = (selection or {}).get("points") or []
    return sorted(
        {
            int(p["point_index"])
            for p in points
            if p.get("curve_number") == measured_trace and "point_index" in p
        }
    )


# Section 1f
st.sidebar.title("Yiyi's project")

uploaded = st.sidebar.file_uploader(
    "1 · Upload EIS files",
    type=["mpr", "mpt", "csv", "txt", "tsv", "dat"],
    accept_multiple_files=True,
    help=(
        "BioLogic .mpr (binary) or .mpt (text export), or a CSV with frequency, "
        "real and imaginary impedance columns. Multiple files are allowed."
    ),
)

sources: list[tuple[str, bytes]] = [(file.name, file.getvalue()) for file in uploaded or []]

# Section 1g
if not sources:
    st.sidebar.caption("No files uploaded yet.")
    st.title("Yiyi's project")
    st.markdown(
        """
**Upload files in the sidebar to begin.**

| Step | What happens |
|---|---|
| **Upload** | One or more BioLogic `.mpr` / `.mpt` files, or CSVs |
| **Parse** | Raw and converted formats are recognised automatically; zero- and invalid-frequency rows are dropped |
| **Split** | Multiple samples, cycles and frequency sweeps in one file become separate curves |
| **Fit** | One circuit for all curves; real and imaginary parts fitted simultaneously |
| **Visualize** | Nyquist, Bode and residual plots, measured against fitted |
| **Export** | Parameters with units and errors, metrics, point-by-point results and 300 dpi figures |
        """
    )
    st.stop()

# Section 1h
payload = tuple(sources)
sweeps, parse_errors = parse_files(payload)

for message in parse_errors:
    st.sidebar.error(message, icon="⚠️")

if not sweeps:
    st.error("No usable EIS data was found in the uploaded files.")
    st.stop()


# Section 1i
st.sidebar.subheader("2 · Equivalent circuit")
preset_options = [*CIRCUIT_PRESETS.keys(), CUSTOM_LABEL]
preset = st.sidebar.selectbox(
    "Circuit",
    preset_options,
    index=preset_options.index(DEFAULT_CIRCUIT),
    on_change=_clear_results,
    help=(
        "One circuit is applied to every selected curve. The list covers the "
        "standard EIS circuits; pick Custom… for anything else."
    ),
)
if preset == CUSTOM_LABEL:
    circuit = st.sidebar.text_input(
        "Custom circuit string",
        value=DEFAULT_CIRCUIT,
        on_change=_clear_results,
        help="impedance.py syntax: '-' in series, 'p(a,b)' in parallel. e.g. R0-p(R1-W1,CPE1)",
    ).strip()
    st.sidebar.caption(
        "Elements: `R` `C` `L` `W` `Wo` `Ws` `CPE` `La` `G` `Gs` `K` `Zarc` "
        "`TLMQ` `T`. Number each one, e.g. `R0`, `CPE1`."
    )
else:
    circuit = preset
    st.sidebar.caption(CIRCUIT_PRESETS[preset])

with st.sidebar.expander("What these circuits mean"):
    st.markdown(
        "\n".join(
            f"- **`{name}`**: {description}"
            for name, description in CIRCUIT_PRESETS.items()
        )
        + "\n- **Custom…**: any other circuit, in impedance.py string syntax."
    )

try:
    param_names, param_units = circuit_parameters(circuit)
except CircuitError as exc:
    st.sidebar.error(str(exc), icon="⚠️")
    st.error(f"Fix the circuit string to continue: {exc}")
    st.stop()

st.sidebar.caption(
    "Parameters: " + ", ".join(f"`{n}`" for n in param_names)
)


# Section 1j
st.sidebar.subheader("3 · Fitting options")
weight_by_modulus = st.sidebar.checkbox(
    "Weight by modulus |Z|",
    value=True,
    help=(
        "impedance.py's standard weighting when experimental variances are "
        "unavailable. Without it, high-impedance points dominate the fit."
    ),
)
global_opt = st.sidebar.checkbox(
    "Global optimisation (basinhopping)",
    value=False,
    help=(
        "Slower. Try this when a fit is stuck in a local minimum. Note that "
        "impedance.py's basinhopping path minimises unweighted RMSE, so the "
        "modulus weighting above does not apply to it."
    ),
)
auto_guess = st.sidebar.checkbox(
    "Auto-estimate initial guess per curve",
    value=True,
    help="Derives starting values from the shape of each spectrum. Uncheck to enter your own.",
)
drop_drift_tail = st.sidebar.checkbox(
    "Drop the low-frequency drift tail",
    value=True,
    help=(
        "Excludes the points where Z' turns around and collapses back towards "
        "the origin, which happens when the cell changed during the sweep. They "
        "are the smallest |Z| in the spectrum, so modulus weighting gives them "
        "the most influence and the fit follows them off the arc. Excluded from "
        "the fit only -- the plots still show every measured point."
    ),
)

f_all = np.concatenate([s.f for s in sweeps])
f_lo_data, f_hi_data = float(f_all.min()), float(f_all.max())
crop = st.sidebar.checkbox(
    "Restrict frequency range",
    value=False,
    help=(
        "Fit only part of the spectrum. Useful when the highest frequencies carry "
        "cable inductance, or the lowest ones drifted during the measurement."
    ),
)
if crop:
    col_lo, col_hi = st.sidebar.columns(2)
    f_lo = col_lo.number_input(
        "f min (Hz)",
        value=f_lo_data,
        format="%.6g",
        help="Points below this frequency are excluded from the fit, not from the plots.",
    )
    f_hi = col_hi.number_input(
        "f max (Hz)",
        value=f_hi_data,
        format="%.6g",
        help="Points above this frequency are excluded from the fit, not from the plots.",
    )
    f_range = (float(f_lo), float(f_hi))
else:
    f_range = None


# Section 1k
st.title("Yiyi's project")


with st.container(border=True):
    st.subheader("Detected curves")
    total_dropped = sum(
        int(s.metadata.get("rows_dropped") or 0)
        for s in {s.source_file: s for s in sweeps}.values()
    )
    st.caption(
        f"{len(sweeps)} curve(s) from {len({s.source_file for s in sweeps})} file(s). "
        f"{total_dropped} row(s) with a zero/invalid frequency or non-finite impedance were discarded."
    )

    summary = pd.DataFrame([s.summary_row() for s in sweeps])
    summary.insert(0, "Fit", True)
    edited = st.data_editor(
        summary,
        hide_index=True,
        width="stretch",
        disabled=[c for c in summary.columns if c != "Fit"],
        column_config={
            "Fit": st.column_config.CheckboxColumn("Fit", help="Include this curve", default=True),
            "f min (Hz)": st.column_config.NumberColumn(format="%.4g"),
            "f max (Hz)": st.column_config.NumberColumn(format="%.4g"),
            "DC bias (V)": st.column_config.NumberColumn(format="%.4f"),
        },
        key="sweep_table",
    )

    selected_ids = set(edited.loc[edited["Fit"], "Sweep"])
    selected = [s for s in sweeps if s.sweep_id in selected_ids]
    if not selected:
        st.warning("Select at least one curve to fit.")
        st.stop()


with st.container(border=True):
    st.subheader("Initial guess and bounds")
    lower_default, upper_default = default_bounds(circuit)
    preview_guess = estimate_initial_guess(selected[0], circuit)

    guess_table = pd.DataFrame(
        {
            "Parameter": param_names,
            "Unit": param_units,
            "Initial guess": preview_guess,
            "Lower bound": lower_default,
            "Upper bound": upper_default,
        }
    )
    if auto_guess:
        st.caption(
            f"Each curve gets its own estimate. Showing the estimate for "
            f"**{selected[0].sweep_id}**; bounds below are shared and editable."
        )
    guess_edited = st.data_editor(
        guess_table,
        hide_index=True,
        width="stretch",
        disabled=["Parameter", "Unit"] + (["Initial guess"] if auto_guess else []),
        column_config={
            "Initial guess": st.column_config.NumberColumn(format="%.6g"),
            "Lower bound": st.column_config.NumberColumn(format="%.6g"),
            "Upper bound": st.column_config.NumberColumn(format="%.6g"),
        },
        key=f"guess_table_{circuit}",
    )

    bounds = (
        [float(v) for v in guess_edited["Lower bound"]],
        [float(v) for v in guess_edited["Upper bound"]],
    )
    manual_guess = [float(v) for v in guess_edited["Initial guess"]]

    if st.button(f"Fit {len(selected)} curve(s) with {circuit}", type="primary"):
        initial_guesses = (
            {} if auto_guess else {s.sweep_id: manual_guess for s in selected}
        )
        progress = st.progress(0.0, text="Fitting…")

        def _tick(fraction: float, label: str) -> None:
            progress.progress(fraction, text=f"Fitting {label}")

        results = fit_all(
            selected,
            circuit,
            initial_guesses,
            bounds=bounds,
            weight_by_modulus=weight_by_modulus,
            f_range=f_range,
            global_opt=global_opt,
            progress=_tick,
            includes=_fit_includes(selected, drop_drift_tail),
        )
        progress.empty()
        st.session_state["results"] = {r.sweep_id: r for r in results}
        st.session_state["fitted_circuit"] = circuit
        st.session_state.pop("bundle", None)

results_map = st.session_state.get("results", {})
results_map = {sid: r for sid, r in results_map.items() if sid in selected_ids}

if not results_map:
    st.info("Set your circuit and options, then press **Fit** above.")
    st.stop()

if st.session_state.get("fitted_circuit") != circuit:
    st.warning(
        f"Results below were fitted with `{st.session_state.get('fitted_circuit')}`. "
        f"Press **Fit** again to use `{circuit}`.",
        icon="⚠️",
    )

ordered_results = [results_map[s.sweep_id] for s in selected if s.sweep_id in results_map]
failed = [r for r in ordered_results if not r.success]
if failed:
    for result in failed:
        st.error(f"**{result.sweep_id}**: {result.message}", icon="⚠️")

for result in ordered_results:
    if result.success and result.message:
        st.warning(f"**{result.sweep_id}**: {result.message}", icon="⚠️")


with st.container(border=True):
    st.subheader("Fitted parameters")
    params_df = export.parameters_frame(ordered_results)
    if not params_df.empty:
        st.dataframe(
            params_df,
            hide_index=True,
            width="stretch",
            column_config={
                "Value": st.column_config.NumberColumn(format="%.6g"),
                "Std. error (1σ)": st.column_config.NumberColumn(format="%.3g"),
                "Rel. error (%)": st.column_config.NumberColumn(format="%.2f"),
                "Initial guess": st.column_config.NumberColumn(format="%.4g"),
            },
        )

    capacitance = export.capacitance_frame(ordered_results)
    if not capacitance.empty:
        st.markdown("**Pseudo-capacitance**")
        st.dataframe(
            capacitance,
            hide_index=True,
            width="stretch",
            column_config={
                "Q (Ohm^-1 s^alpha)": st.column_config.NumberColumn(format="%.4g"),
                "alpha": st.column_config.NumberColumn(format="%.3f"),
                "R (Ohm)": st.column_config.NumberColumn(format="%.4g"),
                "C (F)": st.column_config.NumberColumn(format="%.4g"),
            },
        )
        st.caption(
            "C = Q^(1/α) · R^((1/α) − 1), from BioLogic application note 20. It is "
            "defined only where a CPE sits in parallel with a resistor, so a "
            "blocking electrode reports no value. Zarc is the same branch written "
            "as R, τ and γ, giving C = τ / R."
        )

    with st.expander("Goodness of fit", expanded=True):
        st.dataframe(
            export.metrics_frame(ordered_results),
            hide_index=True,
            width="stretch",
            column_config={
                "RMSE": st.column_config.NumberColumn(format="%.4g"),
                "Chi-squared": st.column_config.NumberColumn(format="%.4g"),
                "Reduced chi-squared": st.column_config.NumberColumn(format="%.4g"),
                "Max |residual| (Ohm)": st.column_config.NumberColumn(format="%.4g"),
                "Mean |Z| rel. residual (%)": st.column_config.NumberColumn(format="%.3f"),
                "Arc coverage (%)": st.column_config.NumberColumn(format="%.1f"),
            },
        )
        st.caption(
            "RMSE is in ohms, over the stacked real and imaginary residuals "
            "(impedance.py's own definition). The relative residual is the more "
            "comparable number across curves of different impedance scale. Arc "
            "coverage is how much of the measured Re Z range the fitted curve "
            "spans: near 100% means the fit follows the whole spectrum, and a "
            "small value means it reproduced only part of it."
        )


with st.container(border=True):
    st.subheader("Measured vs. fitted")
    detail_tab, grid_tab = st.tabs(["Single curve", f"All {len(selected)} curves"])

    with detail_tab:
        chosen_id = st.selectbox(
            "Curve", [s.sweep_id for s in selected], label_visibility="collapsed"
        )
        sweep = next(s for s in selected if s.sweep_id == chosen_id)

        left, right = st.columns(2)

        event = left.plotly_chart(
            plots.nyquist(sweep, results_map.get(chosen_id)),
            width="stretch",
            on_select="rerun",
            selection_mode="box",
            key=f"nyquist_select_{chosen_id}",
        )

        picked = _selected_indices(getattr(event, "selection", None))
        stored = _included()
        if picked and picked != stored.get(chosen_id):
            stored[chosen_id] = picked

            with st.spinner("Refitting this curve…"):
                refit = fit_sweep(
                    sweep,
                    circuit,
                    (
                        estimate_initial_guess(sweep, circuit)
                        if auto_guess
                        else manual_guess
                    ),
                    bounds=bounds,
                    weight_by_modulus=weight_by_modulus,
                    f_range=f_range,
                    global_opt=global_opt,
                    include=picked,
                )
            st.session_state.setdefault("results", {})[chosen_id] = refit
            st.rerun()

        result = results_map.get(chosen_id)
        right.plotly_chart(plots.bode(sweep, result), width="stretch")

        chosen_points = stored.get(chosen_id)
        if chosen_points:
            fit_column, reset_column = st.columns([3, 1], vertical_alignment="center")
            fit_column.caption(
                f"Fitting {len(chosen_points)} of {sweep.n_points} points. "
                "Drag a new box to change the selection."
            )
            if reset_column.button("Use all points", key=f"reset_{chosen_id}"):
                stored[chosen_id] = list(range(sweep.n_points))
                with st.spinner("Refitting this curve…"):
                    st.session_state.setdefault("results", {})[chosen_id] = fit_sweep(
                        sweep,
                        circuit,
                        (
                            estimate_initial_guess(sweep, circuit)
                            if auto_guess
                            else manual_guess
                        ),
                        bounds=bounds,
                        weight_by_modulus=weight_by_modulus,
                        f_range=f_range,
                        global_opt=global_opt,
                    )
                st.rerun()
        else:
            drifted = drift_tail_indices(sweep) if drop_drift_tail else []
            if drifted:
                f_cut = float(sweep.f[drifted].max())
                st.caption(
                    f"Fitting {sweep.n_points - len(drifted)} of {sweep.n_points} "
                    f"points: the {len(drifted)} below {f_cut:.4g} Hz were dropped "
                    "because Z′ turns back towards the origin there, which no "
                    "equivalent circuit can reproduce. Untick **Drop the "
                    "low-frequency drift tail** in the sidebar to keep them, or "
                    "drag a box on the Nyquist chart to choose the points yourself."
                )
            else:
                st.caption(
                    "Fitting all points. Drag a box on the Nyquist chart to fit only "
                    "part of the spectrum."
                )

        if result is not None and result.success:
            st.plotly_chart(plots.residuals(result), width="stretch")

    with grid_tab:
        st.caption(
            "One panel per curve. These spectra span two orders of magnitude in |Z|, "
            "so separate panels are used rather than a single overlay."
        )
        st.plotly_chart(
            plots.nyquist_small_multiples(selected, results_map),
            width="stretch",
        )


with st.container(border=True):
    st.subheader("Export")
    include_figures = st.checkbox(
        "Include 300 dpi PNG figures",
        value=True,
        help=(
            "Publication-resolution Nyquist, Bode and residual plots, one set per "
            "curve. Slower to build and a much larger archive."
        ),
    )
    st.caption(
        "ZIP contains `parameters.csv` (values, 1σ errors, units), `metrics.csv`, "
        "`pointwise.csv` (measured and fitted Z at every frequency), `sweeps.csv`, "
        "a `README.txt` recording the sign convention and fit settings"
        + (", and separate Nyquist / Bode / residual PNGs per curve." if include_figures else ".")
    )

    bundle_signature = (circuit, frozenset(selected_ids), include_figures)

    if st.button("Build results bundle"):
        with st.spinner("Rendering figures and packing the archive…"):
            st.session_state["bundle"] = (
                export.build_zip(
                    selected,
                    results_map,
                    circuit,
                    weighting="modulus (|Z|)" if weight_by_modulus else "unweighted",
                    include_figures=include_figures,
                ),
                bundle_signature,
            )

    stored = st.session_state.get("bundle")
    if stored is not None and stored[1] == bundle_signature:
        st.download_button(
            "⬇ Download results (.zip)",
            data=stored[0],
            file_name="eis_fit_results.zip",
            mime="application/zip",
            type="primary",
        )
    elif stored is not None:
        st.caption(
            "The circuit, curve selection or figure option changed since the last "
            "bundle was built. Build it again to download the matching results."
        )
