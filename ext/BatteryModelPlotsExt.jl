module BatteryModelPlotsExt

using BatteryModel_PH
using Plots

"""
    plot_results(sol, current, p::BatteryParams; kwargs...)

Plot simulation results from `simulate(...)`.

Panels (4 stacked subplots):
1. Terminal voltage V_t  [V]
2. State of charge  [%]
3. RC branch voltages V₁, V₂  [mV]
4. Applied current  [A]

`kwargs` are forwarded to `plot()`.
"""
function BatteryModel_PH.plot_results(sol, current, p::BatteryParams; kwargs...)
    t  = sol.t
    xs = sol.u

    Vt   = [terminal_voltage(x, current(ti), p) for (x, ti) in zip(xs, t)]
    SoCs = [x[1] / p.Q_nom * 100.0 for x in xs]
    V1s  = [grad_hamiltonian(x, p)[2] * 1e3 for x in xs]   # mV
    V2s  = [grad_hamiltonian(x, p)[3] * 1e3 for x in xs]   # mV
    Is   = current.(t)

    p1 = plot(t, Vt;  ylabel="V_t [V]",  label="Terminal voltage", lw=1.5)
    p2 = plot(t, SoCs; ylabel="SoC [%]", label="SoC",              lw=1.5)
    p3 = plot(t, V1s; ylabel="RC [mV]",  label="V₁",               lw=1.5)
         plot!(p3, t, V2s; label="V₂",                              lw=1.5)
    p4 = plot(t, Is;  ylabel="I [A]",    label="Current",           lw=1.5,
              xlabel="Time [s]")

    return plot(p1, p2, p3, p4; layout=(4,1), link=:x,
                size=(900, 900), kwargs...)
end

"""
    plot_results_voltage(sol, voltage, p::BatteryParams; kwargs...)

Plot simulation results from `simulate_voltage(...)`.

Panels (4 stacked subplots):
1. Applied terminal voltage V_t  [V]
2. State of charge  [%]
3. RC branch voltages V₁, V₂  [mV]
4. Terminal current I  [A]  (positive = discharge)

`kwargs` are forwarded to `plot()`.
"""
function BatteryModel_PH.plot_results_voltage(sol, voltage, p::BatteryParams; kwargs...)
    t  = sol.t
    xs = sol.u

    Vts  = voltage.(t)
    SoCs = [x[1] / p.Q_nom * 100.0 for x in xs]
    V1s  = [grad_hamiltonian(x, p)[2] * 1e3 for x in xs]   # mV
    V2s  = [grad_hamiltonian(x, p)[3] * 1e3 for x in xs]   # mV
    Is   = [battery_current(x, vt, p) for (x, vt) in zip(xs, Vts)]

    p1 = plot(t, Vts;  ylabel="V_t [V]",  label="Terminal voltage", lw=1.5)
    p2 = plot(t, SoCs; ylabel="SoC [%]",  label="SoC",              lw=1.5)
    p3 = plot(t, V1s;  ylabel="RC [mV]",  label="V₁",               lw=1.5)
         plot!(p3, t, V2s; label="V₂",                               lw=1.5)
    p4 = plot(t, Is;   ylabel="I [A]",    label="Current",           lw=1.5,
              xlabel="Time [s]")

    return plot(p1, p2, p3, p4; layout=(4,1), link=:x,
                size=(900, 900), kwargs...)
end

"""
    plot_ocv(; n=200)

Plot the OCV curve and parameter dependencies over SoC ∈ [0,1].

Panels:
1. OCV(SoC) at 25 °C
2. R₀, R₁, R₂ at three temperatures (−10, 25, 45 °C)
3. C₁, C₂ at three temperatures
"""
function BatteryModel_PH.plot_ocv(; n=200)
    z  = range(0.0, 1.0; length=n)
    Ts = [263.15, 298.15, 318.15]   # −10, 25, 45 °C
    ls = [:dash, :solid, :dot]
    labels = ["-10°C", "25°C", "45°C"]

    pOCV = plot(z, ocv.(z); ylabel="OCV [V]", xlabel="SoC",
                label="NMC/graphite", lw=2, legend=:bottomright)
    plot!(pOCV, z, ocv_lfp.(z); label="LFP/graphite", lw=2, ls=:dash)

    pR = plot(; ylabel="Resistance [mΩ]", xlabel="SoC")
    for (T, lb, ls_) in zip(Ts, labels, ls)
        plot!(pR, z, R0.(z, T) .* 1e3; label="R₀ $lb", lw=1.5, ls=ls_, color=:blue)
        plot!(pR, z, R1.(z, T) .* 1e3; label="R₁ $lb", lw=1.5, ls=ls_, color=:red)
        plot!(pR, z, R2.(z, T) .* 1e3; label="R₂ $lb", lw=1.5, ls=ls_, color=:green)
    end

    pC = plot(; ylabel="Capacitance [F]", xlabel="SoC")
    for (T, lb, ls_) in zip(Ts, labels, ls)
        plot!(pC, z, C1.(z, T); label="C₁ $lb", lw=1.5, ls=ls_, color=:red)
        plot!(pC, z, C2.(z, T); label="C₂ $lb", lw=1.5, ls=ls_, color=:green)
    end

    return plot(pOCV, pR, pC; layout=(3,1), size=(900, 900))
end

end # module
