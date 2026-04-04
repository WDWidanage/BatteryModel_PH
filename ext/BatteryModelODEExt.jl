module BatteryModelODEExt

using BatteryModel_PH
using OrdinaryDiffEq

"""
    simulate(current, tspan, p::BatteryParams; SoC0=0.8, V1_0=0.0, V2_0=0.0, kwargs...)

Simulate the battery model over `tspan = (t_start, t_end)` [s].

Arguments
---------
- `current`  : callable `I(t)` returning discharge current [A]  (positive = discharge)
- `tspan`    : `(t0, tf)` in seconds
- `p`        : `BatteryParams` (use `default_params()` for defaults)

Keyword arguments
-----------------
- `SoC0`     : initial state of charge ∈ [0,1]   (default 0.8)
- `V1_0`     : initial voltage on RC₁ [V]         (default 0.0)
- `V2_0`     : initial voltage on RC₂ [V]         (default 0.0)
- `solver`   : OrdinaryDiffEq solver               (default `Rodas5P()` — stiff-safe)
- `ocv_fn`   : `SoC -> V` open-circuit curve       (default [`ocv`](@ref); use [`ocv_lfp`](@ref) for LFP)
- `Vt_low`, `Vt_high` : terminate if `V_t` leaves `[Vt_low, Vt_high]` (defaults 2.5 V, 4.25 V; e.g. 2.0–3.65 V for LFP)
- `kwargs`   : forwarded to `solve()`

Returns
-------
`ODESolution` — access with `.t`, `.u`.
For V_t, broadcast with the same chemistry, e.g.
`terminal_voltage.(sol.u, current.(sol.t), Ref(p); ocv_fn=ocv_lfp)`.
"""
function BatteryModel_PH.simulate(
    current,
    tspan,
    p::BatteryParams;
    SoC0   = 0.8,
    V1_0   = 0.0,
    V2_0   = 0.0,
    solver = Rodas5P(),
    ocv_fn = ocv,
    Vt_low = 2.5,
    Vt_high = 4.25,
    kwargs...
)
    q0  = SoC0 * p.Q_nom
    q1_0 = V1_0 * C1(SoC0, p.T)
    q2_0 = V2_0 * C2(SoC0, p.T)
    x0  = [q0, q1_0, q2_0]

    prob_p = (params=p, current=current, ocv_fn=ocv_fn, Vt_low=Vt_low, Vt_high=Vt_high)

    prob = ODEProblem(battery_ode!, x0, tspan, prob_p)

    # Terminate if SoC hits 0 or 1, or V_t leaves [Vt_low, Vt_high]
    cutoff = ContinuousCallback(
        (x, t, integrator) -> begin
            qp  = integrator.p
            SoC = x[1] / qp.params.Q_nom
            Vt  = terminal_voltage(x, qp.current(t), qp.params; ocv_fn=qp.ocv_fn)
            min(SoC - 0.0, 1.0 - SoC, Vt - qp.Vt_low, qp.Vt_high - Vt)
        end,
        terminate!
    )

    return solve(prob, solver; callback=cutoff, kwargs...)
end

"""
    simulate_voltage(voltage, tspan, p::BatteryParams; SoC0=0.8, V1_0=0.0, V2_0=0.0, kwargs...)

Simulate the battery model with **terminal voltage as input** over `tspan = (t_start, t_end)` [s].

Arguments
---------
- `voltage`  : callable `V_t(t)` returning terminal voltage [V]
- `tspan`    : `(t0, tf)` in seconds
- `p`        : `BatteryParams` (use `default_params()` for defaults)

Keyword arguments
-----------------
- `SoC0`     : initial state of charge ∈ [0,1]   (default 0.8)
- `V1_0`     : initial voltage on RC₁ [V]         (default 0.0)
- `V2_0`     : initial voltage on RC₂ [V]         (default 0.0)
- `solver`   : OrdinaryDiffEq solver               (default `Rodas5P()`)
- `ocv_fn`   : `SoC -> V` open-circuit curve       (default [`ocv`](@ref); use [`ocv_lfp`](@ref) for LFP)
- `kwargs`   : forwarded to `solve()`

Returns
-------
`ODESolution` — access with `.t`, `.u`.
Use `battery_current.(sol.u, voltage.(sol.t), Ref(p); ocv_fn=...)` for current timeseries.

Port-Hamiltonian structure
--------------------------
The dynamics follow the voltage-input PH formulation:

    ẋ = −R_v·∇H + g_v·V_t
    I = g_vᵀ·∇H + D·V_t

where `R_v = R + g·gᵀ/R₀` (augmented dissipation), `g_v = −g/R₀`,
and `D = −1/R₀` (feedthrough term). See `ph_matrices_voltage` for details.
"""
function BatteryModel_PH.simulate_voltage(
    voltage,
    tspan,
    p::BatteryParams;
    SoC0   = 0.8,
    V1_0   = 0.0,
    V2_0   = 0.0,
    solver = Rodas5P(),
    ocv_fn = ocv,
    kwargs...
)
    q0   = SoC0 * p.Q_nom
    q1_0 = V1_0 * C1(SoC0, p.T)
    q2_0 = V2_0 * C2(SoC0, p.T)
    x0   = [q0, q1_0, q2_0]

    prob_p = (params=p, voltage=voltage, ocv_fn=ocv_fn)
    prob   = ODEProblem(battery_ode_voltage!, x0, tspan, prob_p)

    # Terminate if SoC hits 0 or 1
    cutoff = ContinuousCallback(
        (x, t, integrator) -> begin
            SoC = x[1] / integrator.p.params.Q_nom
            min(SoC - 0.0, 1.0 - SoC)
        end,
        terminate!
    )

    return solve(prob, solver; callback=cutoff, kwargs...)
end

end # module
