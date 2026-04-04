# ============================================================
#  1C Charge — LFP OCV, Port-Hamiltonian formulation
# ============================================================
#
# Uses `simulate` and `terminal_voltage` with `ocv_fn=ocv_lfp` (same PH
# dynamics as the default model, different OCV curve).
#
# Usage (from this directory):
#   julia --project=. charge_1C_lfp.jl

using Pkg
Pkg.activate(@__DIR__)

using BatteryModel_PH
using LinearAlgebra
using OrdinaryDiffEq
using Plots

# ── Cell parameters (impedance from default; OCV via ocv_lfp) ─
p = default_params(Q_Ah=3.0, T_C=25.0)
I_1C = p.Q_nom / 3600.0

# ── 1C charge from 0 % SoC (LFP terminal-voltage window) ─────
sol = simulate(
    t -> -I_1C,
    (0.0, 1.5 * 3600.0),
    p;
    SoC0 = 0.0,
    ocv_fn = ocv_lfp,
    Vt_low = 2.0,
    Vt_high = 3.65,
)

println("LFP 1C charge (PH model) from 0 % SoC")
println("  final t   = $(round(sol.t[end]/60; digits=1)) min")
println("  final SoC = $(round(sol.u[end][1]/p.Q_nom*100; digits=1)) %")

# ── Post-process: V_t, H, dH/dt = I·y − eᵀRe  (PH with LFP e_q) ─
t_min = sol.t ./ 60.0

Vt = [terminal_voltage(x, -I_1C, p; ocv_fn=ocv_lfp) for x in sol.u]
H  = [hamiltonian(x, p; ocv_fn=ocv_lfp) for x in sol.u]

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

# ── Plot ─────────────────────────────────────────────────────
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
     title=["LFP 1C charge (PH)" "" ""],
     left_margin=5Plots.mm)

display(fig)
savefig(fig, joinpath(@__DIR__, "charge_1C_lfp.png"))
println("\nSaved: charge_1C_lfp.png")
