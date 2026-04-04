# ============================================================
#  1C Charge (LFP) — Sensitivity of terminal voltage V_t and terminal
#  power P_t = V_t·I to each PH state  x = [q, q₁, q₂]  along the trajectory
# ============================================================
#
#  For the PH output  V_t = OCV(SoC) − V₁ − V₂ − R₀·I  (LFP via ocv_lfp),
#  we report  ∂V_t/∂qᵢ  and, with constant charge current I,  ∂P_t/∂qᵢ
#  where  P_t = V_t·I  (same convention as charge_1C_lfp.jl).
#
#  Units:  ∂V_t/∂qᵢ  [V/C] ;  ∂P_t/∂qᵢ  [W/C]  (per coulomb in state i).
#
# Usage (from this directory):
#   julia --project=. charge_1C_lfp_voltage_state_sensitivity.jl

using Pkg
Pkg.activate(@__DIR__)

using Revise
using BatteryModel_PH
using ForwardDiff
using OrdinaryDiffEq
using Plots

# ── Cell parameters & 1C charge (match charge_1C_lfp.jl) ───
p = default_params(Q_Ah=3.0, T_C=25.0)
I_1C = p.Q_nom / 3600.0
I_chg = -I_1C

sol = simulate(
    t -> I_chg,
    (0.0, 1.5 * 3600.0),
    p;
    SoC0 = 0.2,
    ocv_fn = ocv_lfp,
    Vt_low = 2.0,
    Vt_high = 3.65,
)

println("LFP 1C charge — V_t and P_t = V_t·I sensitivity w.r.t. PH states [q, q₁, q₂]")
println("  final t   = $(round(sol.t[end]/60; digits=1)) min")
println("  final SoC = $(round(sol.u[end][1]/p.Q_nom*100; digits=1)) %")

t_min = sol.t ./ 60.0
n = length(sol.u)

# ∂V_t/∂x  from the PH terminal map  V_t(x, I; ocv_lfp)
function ∂Vt_∂x(x::AbstractVector)
    ForwardDiff.gradient(
        xx -> terminal_voltage(xx, I_chg, p; ocv_fn=ocv_lfp),
        x,
    )
end

dV_dq  = Vector{Float64}(undef, n)
dV_dq1 = Vector{Float64}(undef, n)
dV_dq2 = Vector{Float64}(undef, n)

for k in 1:n
    g = ∂Vt_∂x(sol.u[k])
    dV_dq[k]  = g[1]
    dV_dq1[k] = g[2]
    dV_dq2[k] = g[3]
end

# Optional: terminal voltage on the same grid for context
Vt = [terminal_voltage(x, I_chg, p; ocv_fn=ocv_lfp) for x in sol.u]

println("\n∂V_t/∂q  (chemical/OCV path via q):  min=$(round(minimum(dV_dq); digits=4))  max=$(round(maximum(dV_dq); digits=4))  V/C")
println("∂V_t/∂q₁ (fast RC branch):           min=$(round(minimum(dV_dq1); digits=4))  max=$(round(maximum(dV_dq1); digits=4))  V/C")
println("∂V_t/∂q₂ (slow RC branch):           min=$(round(minimum(dV_dq2); digits=4))  max=$(round(maximum(dV_dq2); digits=4))  V/C")

# ── Plot: V_t and one panel per state sensitivity ──────────
pV = plot(t_min, Vt;
     ylabel="V_t  [V]", label="Terminal voltage",
     lw=2, color=:steelblue, legend=:bottomright,
     title="LFP 1C charge — PH terminal voltage")

pq = plot(t_min, dV_dq;
     ylabel="∂V_t/∂q  [V/C]", label="",
     lw=2, color=:darkgreen, legend=false,
     title="∂V_t/∂q  (charge state)")

pq1 = plot(t_min, dV_dq1;
     ylabel="∂V_t/∂q₁  [V/C]", label="",
     lw=2, color=:darkorange, legend=false,
     title="∂V_t/∂q₁  (fast RC)")

pq2 = plot(t_min, dV_dq2;
     ylabel="∂V_t/∂q₂  [V/C]", label="",
     lw=2, color=:purple, legend=false,
     xlabel="Time  [min]",
     title="∂V_t/∂q₂  (slow RC)")

fig = plot(pV, pq, pq1, pq2;
     layout=(4, 1), link=:x, size=(900, 1000),
     left_margin=5Plots.mm)

display(fig)
out_png = joinpath(@__DIR__, "charge_1C_lfp_voltage_state_sensitivity.png")
savefig(fig, out_png)
println("\nSaved: $(basename(out_png))")

# ── Terminal power  P_t = V_t·I  (I fixed ⇒  ∂P_t/∂x = I · ∂V_t/∂x) ──
function terminal_power(x::AbstractVector, I::Real)
    terminal_voltage(x, I, p; ocv_fn=ocv_lfp) * -I
end

function ∂Pt_∂x(x::AbstractVector)
    ForwardDiff.gradient(xx -> terminal_power(xx, I_chg), x)
end

Pt = [terminal_power(x, I_chg) for x in sol.u]

dP_dq  = Vector{Float64}(undef, n)
dP_dq1 = Vector{Float64}(undef, n)
dP_dq2 = Vector{Float64}(undef, n)

for k in 1:n
    gp = ∂Pt_∂x(sol.u[k])
    dP_dq[k]  = gp[1]
    dP_dq1[k] = gp[2]
    dP_dq2[k] = gp[3]
end

println("\n∂P_t/∂q  (chemical/OCV path via q):  min=$(round(minimum(dP_dq); digits=4))  max=$(round(maximum(dP_dq); digits=4))  W/C")
println("∂P_t/∂q₁ (fast RC branch):           min=$(round(minimum(dP_dq1); digits=4))  max=$(round(maximum(dP_dq1); digits=4))  W/C")
println("∂P_t/∂q₂ (slow RC branch):           min=$(round(minimum(dP_dq2); digits=4))  max=$(round(maximum(dP_dq2); digits=4))  W/C")

# ── Plot: P_t and one panel per state sensitivity ──────────
pP = plot(t_min, Pt;
     ylabel="P_t = V_t·I  [W]", label="Terminal power",
     lw=2, color=:steelblue, legend=:bottomright,
     title="LFP 1C charge — PH terminal power (constant I)")

pPq = plot(t_min, dP_dq;
     ylabel="∂P_t/∂q  [W/C]", label="",
     lw=2, color=:darkgreen, legend=false,
     title="∂P_t/∂q  (charge state)")

pPq1 = plot(t_min, dP_dq1;
     ylabel="∂P_t/∂q₁  [W/C]", label="",
     lw=2, color=:darkorange, legend=false,
     title="∂P_t/∂q₁  (fast RC)")

pPq2 = plot(t_min, dP_dq2;
     ylabel="∂P_t/∂q₂  [W/C]", label="",
     lw=2, color=:purple, legend=false,
     xlabel="Time  [min]",
     title="∂P_t/∂q₂  (slow RC)")

figP = plot(pP, pPq, pPq1, pPq2;
     layout=(4, 1), link=:x, size=(900, 1000),
     left_margin=5Plots.mm)

display(figP)
out_png_p = joinpath(@__DIR__, "charge_1C_lfp_power_state_sensitivity.png")
savefig(figP, out_png_p)
println("\nSaved: $(basename(out_png_p))")
