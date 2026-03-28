# ============================================================
#  BatteryModel_PH  —  example simulation
# ============================================================
#
# Usage (from this directory):
#   julia --project=. main.jl
#
# The heavy deps (OrdinaryDiffEq, Plots) are loaded explicitly here
# so that `using BatteryModel_PH` alone stays fast.

using Pkg
Pkg.activate(@__DIR__)

using BatteryModel_PH       # fast core load  (only QuadGK + LinearAlgebra)
using LinearAlgebra
using OrdinaryDiffEq        # heavy dep — activates BatteryModelODEExt
using Plots                 # heavy dep — activates BatteryModelPlotsExt

# ── Cell parameters ──────────────────────────────────────────
p = default_params(Q_Ah=3.0, T_C=25.0)

println("NMC 18650-type cell  |  Q_nom = $(p.Q_nom/3600) Ah  |  T = $(p.T - 273.15) °C")
println("OCV at SoC=0.8 : $(round(ocv(0.8); digits=4)) V")
println("R₀  at SoC=0.8 : $(round(R0(0.8, p.T)*1e3; digits=2)) mΩ")
println("τ₁  at SoC=0.8 : $(round(R1(0.8,p.T)*C1(0.8,p.T); digits=1)) s")
println("τ₂  at SoC=0.8 : $(round(R2(0.8,p.T)*C2(0.8,p.T); digits=1)) s")

# ── Parameter plots ───────────────────────────────────────────
fig_params = plot_ocv()
savefig(fig_params, "ocv_and_params.png")
println("\nSaved: ocv_and_params.png")

# ── Example 1: constant 1C discharge  (I = Q_nom/3600 A) ─────
I_1C = p.Q_nom / 3600.0      # 1 A for a 3 Ah cell

sol1C = simulate(
    t -> I_1C,                # constant discharge current
    (0.0, 4.0 * 3600.0),     # 4 h window (terminates at cutoff)
    p;
    SoC0 = 1.0
)

println("\n1C discharge:  final t = $(round(sol1C.t[end]/3600; digits=3)) h")
println("               final SoC = $(round(sol1C.u[end][1]/p.Q_nom*100; digits=1)) %")

fig1C = plot_results(sol1C, t -> I_1C, p; title="1C Constant Discharge")
savefig(fig1C, "discharge_1C.png")
println("Saved: discharge_1C.png")

# ── Example 2: HPPC-style pulse sequence ─────────────────────
# 10 s discharge pulse (2C), 40 s rest, 10 s charge pulse (1C), 40 s rest
function hppc_current(t)
    t_mod = mod(t, 100.0)
    if t_mod < 10.0
        return  2.0 * I_1C   # discharge
    elseif t_mod < 50.0
        return  0.0
    elseif t_mod < 60.0
        return -1.0 * I_1C   # charge
    else
        return  0.0
    end
end

sol_hppc = simulate(
    hppc_current,
    (0.0, 500.0),
    p;
    SoC0 = 0.5
)

fig_hppc = plot_results(sol_hppc, hppc_current, p; title="HPPC Pulse Sequence")
savefig(fig_hppc, "hppc_pulses.png")
println("Saved: hppc_pulses.png")

# ── Power balance verification ────────────────────────────────
println("\nPower balance check (at initial state, 1C discharge):")
x0   = sol1C.u[1]
I    = I_1C
e_q, V1, V2 = grad_hamiltonian(x0, p)
_, R_mat, _ = ph_matrices(x0, p)
e_vec = [e_q, V1, V2]

dissipation = dot(e_vec, R_mat * e_vec)   # V₁²/R₁ + V₂²/R₂
g_vec = [-1.0, 1.0, 1.0]
port_output = dot(g_vec, e_vec)           # y = gᵀe = −OCV + V₁ + V₂
dH_dt = I * port_output - dissipation

Vt   = terminal_voltage(x0, I, p)
power_check = -Vt * I - R0(x0[1]/p.Q_nom, p.T) * I^2 - dissipation

println("  dH/dt via PH    = $(round(dH_dt; digits=6)) W")
println("  dH/dt via V_t   = $(round(power_check; digits=6)) W  (should match)")

# ── Example 3: constant-voltage charge (V_t = 4.1 V CC/CV phase) ─
println("\n── Voltage-input PH model ──")
V_cv = 4.1   # constant charge voltage [V]

sol_cv = simulate_voltage(
    t -> V_cv,
    (0.0, 4.0 * 3600.0),
    p;
    SoC0 = 0.2
)

println("CV charge at $(V_cv) V:")
println("  final t   = $(round(sol_cv.t[end]/3600; digits=3)) h")
println("  final SoC = $(round(sol_cv.u[end][1]/p.Q_nom*100; digits=1)) %")

fig_cv = plot_results_voltage(sol_cv, t -> V_cv, p; title="Constant-Voltage Charge ($(V_cv) V)")
savefig(fig_cv, "charge_cv.png")
println("Saved: charge_cv.png")

# ── Example 4: CCCV charge profile ────────────────────────────────
# CC phase at 1C until 4.1 V, then hold at 4.1 V (approximated as
# a smooth ramp for the voltage-input model)
println("\nCC/CV charge profile:")

# Use a stepped voltage profile: ramp from OCV(0.2) to 4.1 V over 1 h,
# then hold at 4.1 V.  This approximates the terminal voltage seen in CC→CV.
V_start = terminal_voltage(sol_cv.u[1], 0.0, p)   # OCV at SoC=0.2
V_end   = 4.1
t_ramp  = 3600.0   # 1 h ramp

function cccv_voltage(t)
    if t < t_ramp
        return V_start + (V_end - V_start) * (t / t_ramp)
    else
        return V_end
    end
end

sol_cccv = simulate_voltage(
    cccv_voltage,
    (0.0, 4.0 * 3600.0),
    p;
    SoC0 = 0.2
)

println("  final t   = $(round(sol_cccv.t[end]/3600; digits=3)) h")
println("  final SoC = $(round(sol_cccv.u[end][1]/p.Q_nom*100; digits=1)) %")

fig_cccv = plot_results_voltage(sol_cccv, cccv_voltage, p; title="CC/CV Charge Profile")
savefig(fig_cccv, "charge_cccv.png")
println("Saved: charge_cccv.png")

# ── Voltage-input power balance verification ──────────────────────
println("\nPower balance check (voltage-input PH, initial state of CV charge):")
x0_v = sol_cv.u[1]
Vt0  = V_cv
I0   = battery_current(x0_v, Vt0, p)

e_v  = collect(grad_hamiltonian(x0_v, p))
_, R_v, g_v, D = ph_matrices_voltage(x0_v, p)

dH_ph   = dot(e_v, -R_v * e_v .+ g_v .* Vt0)
r0_v    = R0(clamp(x0_v[1]/p.Q_nom, 0.0, 1.0), p.T)
_, V1_v, V2_v = grad_hamiltonian(x0_v, p)
dH_phys = -Vt0 * I0 - r0_v * I0^2 - V1_v^2/R1(clamp(x0_v[1]/p.Q_nom,0,1),p.T) -
                                      V2_v^2/R2(clamp(x0_v[1]/p.Q_nom,0,1),p.T)

println("  dH/dt via voltage-PH = $(round(dH_ph;   digits=6)) W")
println("  dH/dt via physics    = $(round(dH_phys; digits=6)) W  (should match)")
