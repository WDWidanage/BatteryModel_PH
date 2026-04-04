# ============================================================
#  1C Charge (LFP cell) — Voltage, Hamiltonian, dH/dt
#  and sensitivity of V_t & P w.r.t. R₂_ref
# ============================================================
#
# Usage (from this directory):
#   julia --project=. charge_1C_lfp_sensitivity.jl

using Pkg
Pkg.activate(@__DIR__)

using BatteryModel_PH
using LinearAlgebra
using OrdinaryDiffEq
using ForwardDiff
using Plots

# ── Cell parameters ──────────────────────────────────────────
# Re-use NMC impedance parameters; only the OCV is LFP.
p = default_params(Q_Ah=3.0, T_C=25.0)
I_1C = p.Q_nom / 3600.0

# ── 1C charge from 0 % SoC (`simulate` + `ocv_lfp`) ──────────
sol = simulate(
    t -> -I_1C,
    (0.0, 1.5 * 3600.0),
    p;
    SoC0 = 0.0,
    ocv_fn = ocv_lfp,
    Vt_low = 2.0,
    Vt_high = 3.65,
)

println("LFP 1C charge from 0 % SoC")
println("  final t   = $(round(sol.t[end]/60; digits=1)) min")
println("  final SoC = $(round(sol.u[end][1]/p.Q_nom*100; digits=1)) %")

# ── Post-process ─────────────────────────────────────────────
t_min = sol.t ./ 60.0

Vt = [terminal_voltage(x, -I_1C, p; ocv_fn=ocv_lfp) for x in sol.u]

H = [hamiltonian(x, p; ocv_fn=ocv_lfp) for x in sol.u]

dHdt = map(sol.u) do x
    I = -I_1C
    e_q, V1, V2 = grad_hamiltonian(x, p; ocv_fn=ocv_lfp)
    _, R, g = ph_matrices(x, p)
    e = [e_q, V1, V2]
    y = dot(g, e)
    dissipation = dot(e, R * e)
    return I * y - dissipation
end

P_added = Vt .* I_1C

# ── Sensitivity via ForwardDiff ──────────────────────────────
t_sens = range(0.0, sol.t[end]; length=300)

function solve_ad_lfp(R2_ref_val)
    T_ref = 298.15
    Ea_R2 = 6500.0

    function ode!(dx, x, prm, t)
        bp  = prm.params
        I   = prm.current(t)
        SoC = clamp(x[1] / bp.Q_nom, 0.0, 1.0)
        T   = bp.T

        V1 = x[2] / C1(SoC, T)
        V2 = x[3] / C2(SoC, T)

        r1 = R1(SoC, T)
        r2 = R2_ref_val * exp(Ea_R2 * (1.0/T_ref - 1.0/T)) *
             (1.0 + 0.5*exp(-6.0*SoC) + 0.15*(1.0 - SoC)^2)

        dx[1] = -I
        dx[2] = -V1/r1 + I
        dx[3] = -V2/r2 + I
        return nothing
    end

    x0   = zeros(typeof(R2_ref_val), 3)
    prob = ODEProblem(ode!, x0, (0.0, Float64(sol.t[end])),
                      (params=p, current=t -> -I_1C))
    sol_ad = solve(prob, Rodas5P(); saveat=t_sens, abstol=1e-8, reltol=1e-8)

    map(sol_ad.u) do x
        terminal_voltage(x, -I_1C, p; ocv_fn=ocv_lfp)
    end
end

compute_voltage_lfp(R2_ref_val) = solve_ad_lfp(R2_ref_val)
compute_power_lfp(R2_ref_val)   = solve_ad_lfp(R2_ref_val) .* I_1C

R2_ref_nom = 0.003
dV_dR2 = ForwardDiff.derivative(compute_voltage_lfp, R2_ref_nom)
dP_dR2 = ForwardDiff.derivative(compute_power_lfp,   R2_ref_nom)
t_sens_min = collect(t_sens) ./ 60.0

println("\nSensitivities w.r.t. R₂_ref computed via ForwardDiff ($(length(dP_dR2)) points)")

# ── Plot 1: Voltage, Hamiltonian, dH/dt + Power ─────────────
p1 = plot(t_min, Vt;
     ylabel="V_t  [V]", label="Terminal voltage",
     lw=2, color=:steelblue, legend=:bottomright)

p2 = plot(t_min, H;
     ylabel="H  [J]", label="Hamiltonian",
     lw=2, color=:darkorange, legend=:bottomright)

p3 = plot(t_min, dHdt;
     ylabel="Power  [W]", label="dH/dt",
     xlabel="Time  [min]",
     lw=2, color=:firebrick, legend=:topright)
plot!(p3, t_min, P_added;
     label="Power added", lw=2, color=:seagreen)

fig = plot(p1, p2, p3;
     layout=(3, 1), link=:x, size=(900, 750),
     title=["LFP 1C Charge from 0 % SoC" "" ""],
     left_margin=5Plots.mm)

display(fig)

# ── Plot 2: Sensitivities ───────────────────────────────────
fig_sens = plot(t_sens_min, dP_dR2;
     ylabel="Sensitivity  [·/Ω]", label="∂P/∂R₂_ref  [W/Ω]",
     xlabel="Time  [min]",
     title="LFP — Sensitivity w.r.t. R₂_ref  (ForwardDiff AD)",
     lw=2, color=:purple, legend=:topright,
     size=(900, 400), left_margin=5Plots.mm)
plot!(fig_sens, t_sens_min, dV_dR2;
     label="∂V_t/∂R₂_ref  [V/Ω]", lw=2, color=:teal)

display(fig_sens)
