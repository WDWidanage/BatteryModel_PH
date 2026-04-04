# ============================================================
#  1C Charge from 0 % SoC — Voltage, Hamiltonian & dH/dt
# ============================================================
#
# Usage (from this directory):
#   julia --project=. charge_1C_energy.jl

using Pkg
Pkg.activate(@__DIR__)

using BatteryModel_PH
using LinearAlgebra
using OrdinaryDiffEq
using ForwardDiff
using Plots

# ── Cell parameters ──────────────────────────────────────────
p = default_params(Q_Ah=3.0, T_C=25.0)
I_1C = p.Q_nom / 3600.0   # 1C rate [A]

# ── 1C charge (negative current = charge in discharge convention) ──
sol = simulate(
    t -> -I_1C,
    (0.0, 1.5 * 3600.0),   # 1.5 h window (terminates at cutoff)
    p;
    SoC0 = 0.0
)

println("1C charge from 0 % SoC")
println("  final t   = $(round(sol.t[end]/60; digits=1)) min")
println("  final SoC = $(round(sol.u[end][1]/p.Q_nom*100; digits=1)) %")

# ── Post-process ─────────────────────────────────────────────
t_min = sol.t ./ 60.0   # time in minutes

Vt = [terminal_voltage(x, -I_1C, p) for x in sol.u]
H  = [hamiltonian(x, p)             for x in sol.u]

# dH/dt via PH power balance:  dH/dt = I·y − eᵀRe
#   y     = gᵀe = −OCV + V₁ + V₂
#   eᵀRe = V₁²/R₁ + V₂²/R₂
dHdt = map(sol.u) do x
    SoC = clamp(x[1] / p.Q_nom, 0.0, 1.0)
    e_q, V1, V2 = grad_hamiltonian(x, p)
    _, R_mat, g_vec = ph_matrices(x, p)
    e = [e_q, V1, V2]
    y = dot(g_vec, e)                # port output
    dissipation = dot(e, R_mat * e)  # V₁²/R₁ + V₂²/R₂
    return -I_1C * y - dissipation
end

# Power added to the cell:  P = V_t · |I|  (V_t × charge current magnitude)
P_added = Vt .* I_1C

# ── Sensitivity  ∂P/∂R₂_ref  via forward-mode AD ─────────────
# Propagate a ForwardDiff Dual through the ODE solve so that
# the full state trajectory is differentiated w.r.t. R₂_ref.

t_sens = range(0.0, sol.t[end]; length=300)

function solve_ad(R2_ref_val)
    T_ref = 298.15
    Ea_R2 = 6500.0

    function ode!(dx, x, prm, t)
        bp  = prm.params
        I   = prm.current(t)
        SoC = clamp(x[1] / bp.Q_nom, 0.0, 1.0)
        T   = bp.T

        e_q = ocv(SoC)
        V1  = x[2] / C1(SoC, T)
        V2  = x[3] / C2(SoC, T)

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
        SoC = clamp(x[1] / p.Q_nom, 0.0, 1.0)
        Vt  = ocv(SoC) - x[2]/C1(SoC, p.T) - x[3]/C2(SoC, p.T) -
              R0(SoC, p.T)*(-I_1C)
        return Vt
    end
end

compute_voltage(R2_ref_val) = solve_ad(R2_ref_val)
compute_power(R2_ref_val)   = solve_ad(R2_ref_val) .* I_1C

R2_ref_nom = 0.003
dV_dR2 = ForwardDiff.derivative(compute_voltage, R2_ref_nom)
dP_dR2 = ForwardDiff.derivative(compute_power,   R2_ref_nom)
t_sens_min = collect(t_sens) ./ 60.0

println("\nSensitivities w.r.t. R₂_ref computed via ForwardDiff ($(length(dP_dR2)) points)")

# ── Plot ─────────────────────────────────────────────────────
p1 = plot(t_min, Vt;
     ylabel="V_t  [V]", label="Terminal voltage",
     lw=2, color=:steelblue, legend=:bottomright)

p2 = plot(t_min, H;
     ylabel="H  [J]", label="Hamiltonian",
     lw=2, color=:darkorange, legend=:bottomright)

p3 = plot(t_min, dHdt;
     ylabel="Power  [W]", label="dH/dt",
     lw=2, color=:firebrick, legend=:topright)
plot!(p3, t_min, P_added;
     label="Power added", lw=2, color=:seagreen)

fig = plot(p1, p2, p3;
     layout=(3, 1), link=:x, size=(900, 750),
     title=["1C Charge from 0 % SoC" "" ""],
     left_margin=5Plots.mm)

display(fig)

fig_sens = plot(t_sens_min, dP_dR2;
     ylabel="Sensitivity  [·/Ω]", label="∂P/∂R₂_ref  [W/Ω]",
     xlabel="Time  [min]",
     title="Sensitivity w.r.t. R₂_ref  (ForwardDiff AD)",
     lw=2, color=:purple, legend=:topright,
     size=(500, 400), left_margin=5Plots.mm)
plot!(fig_sens, t_sens_min, dV_dR2;
     label="∂V_t/∂R₂_ref  [V/Ω]", lw=2, color=:teal)

display(fig_sens)
