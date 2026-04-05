# ============================================================
#  EKF on LFP — Current-Input vs Voltage-Input Comparison
# ============================================================
#
#  LFP cells have a flat OCV plateau (~3.3 V) over 20–80 % SoC,
#  making SoC nearly unobservable from terminal voltage alone.
#
#  The voltage-input PH formulation flips the port:
#    • Input  = measured voltage  V_t
#    • Output = terminal current  I = (OCV − V₁ − V₂ − V_t) / R₀
#  The 1/R₀ amplification dramatically improves the measurement
#  Jacobian, restoring SoC observability in the flat-OCV region.
#
#  This script compares three EKF configurations on LFP:
#    A) Current-input  EKF, voltage measurement   (standard)
#    B) Current-input  EKF, power   measurement
#    C) Voltage-input  EKF, current measurement   (dual PH port)
#
#  Scenario 1:  1C charge, unknown initial SoC
#               (true 20 %, EKF 0 %)
#
#  Scenario 2:  Charge/discharge cycling 20–80 %,
#               unknown initial SoC (EKF 0 %)
#
# Usage (from this directory):
#   julia --project=. ekf_lfp_comparison.jl

using Pkg
Pkg.activate(@__DIR__)

using BatteryModel_PH
using OrdinaryDiffEq
using Plots
using Random
using LinearAlgebra

Random.seed!(42)

# ── Cell parameters (LFP) ────────────────────────────────────
p    = default_params(Q_Ah=3.0, T_C=25.0)
I_1C = p.Q_nom / 3600.0          # 3 A  (true 1C)
I_chg = -I_1C                    # negative = charge

# ── Noise parameters ─────────────────────────────────────────
σ_V = 1e-3                       # voltage sensor noise  [V]
σ_I = 5e-3                      # current sensor noise  [A]

# Process noise — low (trust the model)
Q_ekf = diagm([0.1^2, 0.01^2, 0.01^2])

# Initial covariance (large SoC uncertainty)
P0 = diagm([(0.20 * p.Q_nom)^2, 0.1^2, 0.1^2])

# Measurement noise variances
R_voltage = σ_V^2
R_current = σ_I^2

dt = 1.0                         # EKF sample period [s]

make_x0(SoC0) = [SoC0 * p.Q_nom, 0.0, 0.0]

mean(v) = sum(v) / length(v)
rmse(e) = sqrt(mean(e .^ 2))

# Marginal σ(SoC) [%] from EKF covariance on q = x[1]  (Var(SoC) = P₁₁ / Q_nom²)
soc_sigma_pct(Pk::AbstractMatrix, Qnom::Real) =
    sqrt(max(Pk[1, 1], 0.0)) / Qnom * 100

# ================================================================
#  Scenario 1 — 1C charge, unknown initial SoC
# ================================================================

SoC0_true = 0.2
SoC0_ekf  = 0.1
ocv_fn = ocv_lfp

println("═══ LFP EKF Comparison ═══")
println("\n─── Scenario 1: 1C charge (true $(Int(SoC0_true*100)) %, ",
        "EKF $(Int(SoC0_ekf*100)) %) ───")

sol1 = simulate(t -> I_chg, (0.0, 3600.0), p;
                SoC0 = SoC0_true, ocv_fn = ocv_fn,
                Vt_low = 2.0, Vt_high = 3.65)

t1     = collect(0.0:dt:sol1.t[end])
N1     = length(t1)
x1_true = [sol1(t) for t in t1]
SoC1_true = [x[1] / p.Q_nom for x in x1_true]

I1_true  = fill(I_chg, N1)
Vt1_true = [terminal_voltage(x, I_chg, p; ocv_fn=ocv_fn) for x in x1_true]

# Noisy measurements
V1_meas   = Vt1_true .+ σ_V .* randn(N1)
noise_I1  = σ_I .* randn(N1)
I1_meas   = I1_true .+ noise_I1
V1_meas_p = Vt1_true .+ σ_V .* randn(N1)
P1_meas   = V1_meas_p .* I1_meas
R1_power  = [I1_meas[k]^2 * σ_V^2 + V1_meas_p[k]^2 * σ_I^2
             for k in 1:N1]

# A) Current-input EKF, voltage measurement
ekf_1A = run_ekf(t1, V1_meas, I1_true, p;
    x0 = make_x0(SoC0_ekf), P0 = P0, Q = Q_ekf,
    R = R_voltage, measurement_fn = terminal_voltage, ocv_fn = ocv_fn)

# B) Current-input EKF, power measurement
ekf_1B = run_ekf(t1, P1_meas, I1_meas, p;
    x0 = make_x0(SoC0_ekf), P0 = P0, Q = Q_ekf,
    R = R1_power, measurement_fn = terminal_power, ocv_fn = ocv_fn)

# C) Voltage-input EKF, current measurement
ekf_1C = run_ekf_voltage(t1, I1_meas, V1_meas, p;
    x0 = make_x0(SoC0_ekf), P0 = P0, Q = Q_ekf,
    R = R_current, measurement_fn = battery_current, ocv_fn = ocv_fn)

err_1A = (ekf_1A.SoC_est .- SoC1_true) .* 100
err_1B = (ekf_1B.SoC_est .- SoC1_true) .* 100
err_1C = (ekf_1C.SoC_est .- SoC1_true) .* 100

println("  A  voltage meas  — RMSE: $(round(rmse(err_1A); digits=3)) %")
println("  B  power   meas  — RMSE: $(round(rmse(err_1B); digits=3)) %")
println("  C  current meas  — RMSE: $(round(rmse(err_1C); digits=3)) %")

# ── Plot: Scenario 1 ─────────────────────────────────────────
t1_min = t1 ./ 60.0

σ1A = [soc_sigma_pct(Pk, p.Q_nom) for Pk in ekf_1A.P]
σ1B = [soc_sigma_pct(Pk, p.Q_nom) for Pk in ekf_1B.P]
σ1C = [soc_sigma_pct(Pk, p.Q_nom) for Pk in ekf_1C.P]

p1s = plot(t1_min, SoC1_true .* 100;
    label="True", lw=2, color=:black, ls=:dash,
    ylabel="SoC  [%]",
    title="LFP Scenario 1 — 1C charge, unknown IC (shaded: EKF ±2σ)",
    legend=:topleft)
plot!(p1s, t1_min, ekf_1A.SoC_est .* 100;
    ribbon=2 .* σ1A, fillalpha=0.22,
    label="A: voltage meas", lw=1.5, color=:steelblue)
plot!(p1s, t1_min, ekf_1B.SoC_est .* 100;
    ribbon=2 .* σ1B, fillalpha=0.22,
    label="B: power meas", lw=1.5, color=:firebrick)
plot!(p1s, t1_min, ekf_1C.SoC_est .* 100;
    ribbon=2 .* σ1C, fillalpha=0.22,
    label="C: current meas (V-input)", lw=2, color=:seagreen)

p1e = plot(t1_min, err_1A;
    ribbon=2 .* σ1A, fillalpha=0.22,
    label="A: voltage", lw=1.5, color=:steelblue,
    ylabel="SoC error  [%]", xlabel="Time  [min]",
    title="Scenario 1 — error (±2σ from P₁₁)",
    legend=:bottomright)
plot!(p1e, t1_min, err_1B;
    ribbon=2 .* σ1B, fillalpha=0.22,
    label="B: power", lw=1.5, color=:firebrick)
plot!(p1e, t1_min, err_1C;
    ribbon=2 .* σ1C, fillalpha=0.22,
    label="C: current (V-input)", lw=2, color=:seagreen)
hline!(p1e, [0.0]; color=:gray, ls=:dot, label="")

# ================================================================
#  Scenario 2 — Charge/discharge cycling 20–80 %, unknown IC
# ================================================================

N_cycles = 3
SoC_low  = 0.2
SoC_high = 0.8

println("\n─── Scenario 2: $(N_cycles)-cycle LFP $(Int(SoC_low*100))–",
        "$(Int(SoC_high*100)) % (EKF starts $(Int(SoC0_ekf*100)) %) ───")

# ── Build true cycling trajectory ─────────────────────────────
t2_list = [0.0]
x2_list = [Float64[SoC_low * p.Q_nom, 0.0, 0.0]]
I2_list = [I_chg]

SoC_now = SoC_low
V1_now  = 0.0
V2_now  = 0.0

for cyc in 1:N_cycles
    global SoC_now, V1_now, V2_now

    # Charge
    headroom = (SoC_high - SoC_now + 0.05) * p.Q_nom / I_1C
    sol_chg  = simulate(t -> -I_1C, (0.0, headroom), p;
                        SoC0 = SoC_now, V1_0 = V1_now, V2_0 = V2_now,
                        ocv_fn = ocv_fn, Vt_low = 2.0, Vt_high = 3.65)
    for t_i in dt:dt:sol_chg.t[end]
        x_i   = sol_chg(t_i)
        soc_i = x_i[1] / p.Q_nom
        push!(t2_list, t2_list[end] + dt)
        push!(x2_list, collect(x_i))
        push!(I2_list, -I_1C)
        soc_i >= SoC_high && break
    end
    x_end   = x2_list[end]
    SoC_now = x_end[1] / p.Q_nom
    V1_now  = x_end[2] / C1(SoC_now, p.T)
    V2_now  = x_end[3] / C2(SoC_now, p.T)

    # Discharge
    headroom = (SoC_now - SoC_low + 0.05) * p.Q_nom / I_1C
    sol_dis  = simulate(t -> I_1C, (0.0, headroom), p;
                        SoC0 = SoC_now, V1_0 = V1_now, V2_0 = V2_now,
                        ocv_fn = ocv_fn, Vt_low = 2.0, Vt_high = 3.65)
    for t_i in dt:dt:sol_dis.t[end]
        x_i   = sol_dis(t_i)
        soc_i = x_i[1] / p.Q_nom
        push!(t2_list, t2_list[end] + dt)
        push!(x2_list, collect(x_i))
        push!(I2_list, I_1C)
        soc_i <= SoC_low && break
    end
    x_end   = x2_list[end]
    SoC_now = x_end[1] / p.Q_nom
    V1_now  = x_end[2] / C1(SoC_now, p.T)
    V2_now  = x_end[3] / C2(SoC_now, p.T)
end

t2       = collect(Float64, t2_list)
x2_true  = x2_list
SoC2_true = [x[1] / p.Q_nom for x in x2_true]
I2_true  = collect(Float64, I2_list)
N2       = length(t2)

Vt2_true = [terminal_voltage(x2_true[k], I2_true[k], p; ocv_fn=ocv_fn)
            for k in 1:N2]

println("  trajectory: $(N2) samples  ($(round(t2[end]/60; digits=1)) min)")

# Noisy measurements
V2_meas   = Vt2_true .+ σ_V .* randn(N2)
noise_I2  = σ_I .* randn(N2)
I2_meas   = I2_true .+ noise_I2
V2_meas_p = Vt2_true .+ σ_V .* randn(N2)
P2_meas   = V2_meas_p .* I2_meas
R2_power  = [I2_meas[k]^2 * σ_V^2 + V2_meas_p[k]^2 * σ_I^2
             for k in 1:N2]

# A) Current-input EKF, voltage measurement
ekf_2A = run_ekf(t2, V2_meas, I2_true, p;
    x0 = make_x0(SoC0_ekf), P0 = P0, Q = Q_ekf,
    R = R_voltage, measurement_fn = terminal_voltage, ocv_fn = ocv_fn)

# B) Current-input EKF, power measurement
ekf_2B = run_ekf(t2, P2_meas, I2_meas, p;
    x0 = make_x0(SoC0_ekf), P0 = P0, Q = Q_ekf,
    R = R2_power, measurement_fn = terminal_power, ocv_fn = ocv_fn)

# C) Voltage-input EKF, current measurement
ekf_2C = run_ekf_voltage(t2, I2_meas, V2_meas, p;
    x0 = make_x0(SoC0_ekf), P0 = P0, Q = Q_ekf,
    R = R_current, measurement_fn = battery_current, ocv_fn = ocv_fn)

err_2A = (ekf_2A.SoC_est .- SoC2_true) .* 100
err_2B = (ekf_2B.SoC_est .- SoC2_true) .* 100
err_2C = (ekf_2C.SoC_est .- SoC2_true) .* 100

println("  A  voltage meas  — RMSE: $(round(rmse(err_2A); digits=3)) %")
println("  B  power   meas  — RMSE: $(round(rmse(err_2B); digits=3)) %")
println("  C  current meas  — RMSE: $(round(rmse(err_2C); digits=3)) %")

# ── Plot: Scenario 2 ─────────────────────────────────────────
t2_min = t2 ./ 60.0

σ2A = [soc_sigma_pct(Pk, p.Q_nom) for Pk in ekf_2A.P]
σ2B = [soc_sigma_pct(Pk, p.Q_nom) for Pk in ekf_2B.P]
σ2C = [soc_sigma_pct(Pk, p.Q_nom) for Pk in ekf_2C.P]

p2s = plot(t2_min, SoC2_true .* 100;
    label="True", lw=2, color=:black, ls=:dash,
    ylabel="SoC  [%]",
    title="LFP Scenario 2 — $(N_cycles)-cycle 20–80 %, unknown IC (shaded: EKF ±2σ)",
    legend=:topleft)
plot!(p2s, t2_min, ekf_2A.SoC_est .* 100;
    ribbon=2 .* σ2A, fillalpha=0.22,
    label="A: voltage meas", lw=1.5, color=:steelblue)
plot!(p2s, t2_min, ekf_2B.SoC_est .* 100;
    ribbon=2 .* σ2B, fillalpha=0.22,
    label="B: power meas", lw=1.5, color=:firebrick)
plot!(p2s, t2_min, ekf_2C.SoC_est .* 100;
    ribbon=2 .* σ2C, fillalpha=0.22,
    label="C: current meas (V-input)", lw=2, color=:seagreen)

p2e = plot(t2_min, err_2A;
    ribbon=2 .* σ2A, fillalpha=0.22,
    label="A: voltage", lw=1.5, color=:steelblue,
    ylabel="SoC error  [%]", xlabel="Time  [min]",
    title="Scenario 2 — error (±2σ from P₁₁)",
    legend=:topright)
plot!(p2e, t2_min, err_2B;
    ribbon=2 .* σ2B, fillalpha=0.22,
    label="B: power", lw=1.5, color=:firebrick)
plot!(p2e, t2_min, err_2C;
    ribbon=2 .* σ2C, fillalpha=0.22,
    label="C: current (V-input)", lw=2, color=:seagreen)
hline!(p2e, [0.0]; color=:gray, ls=:dot, label="")

# ── Measured V & I vs time (separate figure) ─────────────────
pm1_V = plot(t1_min, Vt1_true;
    label="True V_t", lw=1.5, ls=:dash, color=:gray,
    ylabel="V_t  [V]",
    title="Scenario 1 — noisy measurements vs time")
plot!(pm1_V, t1_min, V1_meas;
    label="Measured V_t", lw=1, color=:steelblue, alpha=0.85)

pm1_I = plot(t1_min, I1_true;
    label="True I", lw=1.5, ls=:dash, color=:gray,
    ylabel="I  [A]")
plot!(pm1_I, t1_min, I1_meas;
    label="Measured I", lw=1, color=:darkorange, alpha=0.85)

pm2_V = plot(t2_min, Vt2_true;
    label="True V_t", lw=1.5, ls=:dash, color=:gray,
    ylabel="V_t  [V]",
    title="Scenario 2 — noisy measurements vs time")
plot!(pm2_V, t2_min, V2_meas;
    label="Measured V_t", lw=1, color=:steelblue, alpha=0.85)

pm2_I = plot(t2_min, I2_true;
    label="True I", lw=1.5, ls=:dash, color=:gray,
    ylabel="I  [A]", xlabel="Time  [min]")
plot!(pm2_I, t2_min, I2_meas;
    label="Measured I", lw=1, color=:darkorange, alpha=0.85)

fig_meas = plot(pm1_V, pm1_I, pm2_V, pm2_I;
    layout=(4, 1), size=(900, 1000), link=:x,
    left_margin=5Plots.mm, bottom_margin=3Plots.mm)

display(fig_meas)

out_meas = joinpath(@__DIR__, "ekf_lfp_comparison_measurements.png")
savefig(fig_meas, out_meas)
println("\nSaved: $(basename(out_meas))")

# ── Combined figure ──────────────────────────────────────────
fig = plot(p1s, p1e, p2s, p2e;
    layout=(2, 2), size=(1300, 900), link=:none,
    left_margin=5Plots.mm, bottom_margin=3Plots.mm)

display(fig)

out_png = joinpath(@__DIR__, "ekf_lfp_comparison.png")
savefig(fig, out_png)
println("\nSaved: $(basename(out_png))")

# ── Summary ──────────────────────────────────────────────────
println("\n═══ RMSE Summary [% SoC] ═══")
println("                       Voltage   Power   Current (V-input)")
println("  Scenario 1 (charge): ",
    "$(lpad(round(rmse(err_1A); digits=3), 7))   ",
    "$(lpad(round(rmse(err_1B); digits=3), 7))   ",
    "$(lpad(round(rmse(err_1C); digits=3), 7))")
println("  Scenario 2 (cycle):  ",
    "$(lpad(round(rmse(err_2A); digits=3), 7))   ",
    "$(lpad(round(rmse(err_2B); digits=3), 7))   ",
    "$(lpad(round(rmse(err_2C); digits=3), 7))")
