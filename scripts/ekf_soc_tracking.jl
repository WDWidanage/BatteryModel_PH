# ============================================================
#  EKF SoC Tracking — Voltage vs Power Measurement
# ============================================================
#
#  Compares SoC estimation when the Extended Kalman Filter uses
#  terminal voltage or terminal power as the measured signal.
#
#  Scenario 1:  Known initial SoC  (true = 0.2, EKF = 0.2)
#  Scenario 2:  Unknown initial SoC (true = 0.2, EKF = 0.0)
#
#  The true battery trajectory is generated with `simulate`,
#  resampled to a 1 s grid, and corrupted with realistic noise.
#
# Usage (from this directory):
#   julia --project=. ekf_soc_tracking.jl

using Pkg
Pkg.activate(@__DIR__)

using BatteryModel_PH
using OrdinaryDiffEq
using Plots
using Random
using LinearAlgebra

Random.seed!(42)

# ── Cell parameters ──────────────────────────────────────────
p    = default_params(Q_Ah=3.0, T_C=25.0)
I_1C = 5*p.Q_nom / 3600.0          # 3 A
I_chg = -I_1C                    # negative = charge

# ── Noise parameters ─────────────────────────────────────────
σ_V = 0.1e-3                       # voltage measurement noise  [V]
σ_I = 0.1e-3                      # current measurement noise  [A]

# Process noise — low (trust the model)
Q_ekf = diagm([0.001^2, 0.001^2, 0.001^2])

# Initial covariance for known-IC scenario
P0_known = diagm([1.0^2, 0.1^2, 0.1^2])

# Initial covariance for unknown-IC scenario (large SoC uncertainty)
P0_unknown = diagm([0.1^2, 0.1^2, 0.1^2])

# ── True model simulation ────────────────────────────────────
SoC0_true = 0.0
soc_ekf = 0.5

sol = simulate(
    t -> I_chg,
    (0.0, 3600.0),
    p;
    SoC0 = SoC0_true,
    ocv_fn = ocv_lfp,
)

# Resample to uniform dt = 1 s grid
dt    = 1.0
t_ekf = collect(0.0:dt:sol.t[end])
N     = length(t_ekf)

x_true = [sol(t) for t in t_ekf]
SoC_true = [x[1] / p.Q_nom for x in x_true]

I_true = fill(I_chg, N)
Vt_true = [terminal_voltage(x, I_chg, p; ocv_fn=ocv_lfp) for x in x_true]
Pt_true = [terminal_power(x, I_chg, p; ocv_fn=ocv_lfp)   for x in x_true]

# ── Generate noisy measurements ──────────────────────────────
# Voltage case: V_meas = V_true + noise_V, current known exactly
noise_V_for_voltage = σ_V .* randn(N)
V_meas = Vt_true .+ noise_V_for_voltage

# Power case: both V and I are noisy
noise_V_for_power = σ_V .* randn(N)
noise_I = σ_I .* randn(N)
I_meas  = I_true .+ noise_I
V_meas_for_power = Vt_true .+ noise_V_for_power
P_meas  = V_meas_for_power .* I_meas

# Time-varying R for power measurement:
#   Var(P) ≈ I² σ_V² + V_t² σ_I²
# This form is correct if power is computed as P = V * I
# and V and I are uncorrelated, with standard deviations σ_V, σ_I.
# The formula neglects covariance (which is zero for independent noise).
# In EKF, the predicted I and V_t should be used for each step's R.
# Here, we use the true values for constructing the R vector as an approximation;
# for full correctness, update R each step using current EKF predictions.
# Reference: Var(P) = (∂P/∂V)² Var(V) + (∂P/∂I)² Var(I)
#            = I² σ_V² + V_t² σ_I² for P = V_t * I
R_voltage = σ_V^2

R_power = [I_meas[k]^2 * σ_V^2 + V_meas_for_power[k]^2 * σ_I^2
           for k in 1:N]

# ── Helper: build initial state vector ───────────────────────
function make_x0(SoC0)
    q0 = SoC0 * p.Q_nom
    return [q0, 0.0, 0.0]
end

# ── Scenario 1: Known initial SoC ────────────────────────────
println("─── Scenario 1: Known initial SoC ───")

ekf_V1 = run_ekf(t_ekf, V_meas, I_true, p;
    x0             = make_x0(SoC0_true),
    P0             = P0_known,
    Q              = Q_ekf,
    R              = R_voltage,
    measurement_fn = terminal_voltage,
    ocv_fn = ocv_lfp,
)

ekf_P1 = run_ekf(t_ekf, P_meas, I_meas, p;
    x0             = make_x0(SoC0_true),
    P0             = P0_known,
    Q              = Q_ekf,
    R              = R_power,
    measurement_fn = terminal_power,
    ocv_fn = ocv_lfp,
)

println("  Voltage EKF — final SoC: $(round(ekf_V1.SoC_est[end]*100; digits=2)) %")
println("  Power   EKF — final SoC: $(round(ekf_P1.SoC_est[end]*100; digits=2)) %")
println("  True          final SoC: $(round(SoC_true[end]*100; digits=2)) %")

# ── Scenario 2: Unknown initial SoC ─────────────────────────
println("\n─── Scenario 2: Unknown initial SoC (true 20 %, EKF 0 %) ───")

ekf_V2 = run_ekf(t_ekf, V_meas, I_true, p;
    x0             = make_x0(soc_ekf),
    P0             = P0_unknown,
    Q              = Q_ekf,
    R              = R_voltage,
    measurement_fn = terminal_voltage,
    ocv_fn = ocv_lfp,
)

ekf_P2 = run_ekf(t_ekf, P_meas, I_meas, p;
    x0             = make_x0(soc_ekf),
    P0             = P0_unknown,
    Q              = Q_ekf,
    R              = R_power,
    measurement_fn = terminal_power,
    ocv_fn = ocv_lfp,
)

println("  Voltage EKF — final SoC: $(round(ekf_V2.SoC_est[end]*100; digits=2)) %")
println("  Power   EKF — final SoC: $(round(ekf_P2.SoC_est[end]*100; digits=2)) %")
println("  True          final SoC: $(round(SoC_true[end]*100; digits=2)) %")

# ── SoC error [%] ────────────────────────────────────────────
err_V1 = (ekf_V1.SoC_est .- SoC_true) .* 100
err_P1 = (ekf_P1.SoC_est .- SoC_true) .* 100
err_V2 = (ekf_V2.SoC_est .- SoC_true) .* 100
err_P2 = (ekf_P2.SoC_est .- SoC_true) .* 100

t_min = t_ekf ./ 60.0

# ── Plot: Scenario 1 ─────────────────────────────────────────
p1_soc = plot(t_min, SoC_true .* 100;
    label="True", lw=2, color=:black, ls=:dash,
    ylabel="SoC  [%]",
    title="Scenario 1 — Known initial SoC",
    legend=:bottomright)
plot!(p1_soc, t_min, ekf_V1.SoC_est .* 100;
    label="EKF (voltage)", lw=1.5, color=:steelblue)
plot!(p1_soc, t_min, ekf_P1.SoC_est .* 100;
    label="EKF (power)", lw=1.5, color=:firebrick)

p1_err = plot(t_min, err_V1;
    label="Voltage", lw=1.5, color=:steelblue,
    ylabel="SoC error  [%]",
    xlabel="Time  [min]",
    legend=:topright)
plot!(p1_err, t_min, err_P1;
    label="Power", lw=1.5, color=:firebrick)
hline!(p1_err, [0.0]; color=:gray, ls=:dot, label="")

# ── Plot: Scenario 2 ─────────────────────────────────────────
p2_soc = plot(t_min, SoC_true .* 100;
    label="True", lw=2, color=:black, ls=:dash,
    ylabel="SoC  [%]",
    title="Scenario 2 — Unknown initial SoC (true 20 %, EKF 0 %)",
    legend=:bottomright)
plot!(p2_soc, t_min, ekf_V2.SoC_est .* 100;
    label="EKF (voltage)", lw=1.5, color=:steelblue)
plot!(p2_soc, t_min, ekf_P2.SoC_est .* 100;
    label="EKF (power)", lw=1.5, color=:firebrick)

p2_err = plot(t_min, err_V2;
    label="Voltage", lw=1.5, color=:steelblue,
    ylabel="SoC error  [%]",
    xlabel="Time  [min]",
    legend=:topright)
plot!(p2_err, t_min, err_P2;
    label="Power", lw=1.5, color=:firebrick)
hline!(p2_err, [0.0]; color=:gray, ls=:dot, label="")

# ── Combined figure ──────────────────────────────────────────
fig = plot(p1_soc, p1_err, p2_soc, p2_err;
    layout=(2, 2), size=(1200, 800), link=:x,
    left_margin=5Plots.mm, bottom_margin=3Plots.mm)

display(fig)

out_png = joinpath(@__DIR__, "ekf_soc_tracking.png")
savefig(fig, out_png)
println("\nSaved: $(basename(out_png))")

# ── Summary statistics (Scenarios 1 & 2) ─────────────────────
println("\n─── RMSE summary [% SoC] ───")
mean(v) = sum(v) / length(v)
rmse(e) = sqrt(mean(e .^ 2))

println("  Scenario 1 — Voltage: $(round(rmse(err_V1); digits=4)) %")
println("  Scenario 1 — Power:   $(round(rmse(err_P1); digits=4)) %")
println("  Scenario 2 — Voltage: $(round(rmse(err_V2); digits=4)) %")
println("  Scenario 2 — Power:   $(round(rmse(err_P2); digits=4)) %")

# ================================================================
#  Scenario 3 — Charge/Discharge Cycling with Unknown Initial SoC
# ================================================================
#
#  True cell cycles between SoC_low and SoC_high at 1C for
#  N_cycles full cycles.  The EKF starts from SoC = 0 %.

N_cycles  = 3          # number of full charge–discharge cycles
SoC_low   = 0.2
SoC_high  = 0.8
SoC0_ekf3 = 0.1        # EKF initial SoC guess

println("\n─── Scenario 3: $(N_cycles)-cycle charge/discharge ",
        "($(Int(SoC_low*100))–$(Int(SoC_high*100)) % SoC, ",
        "EKF starts $(Int(SoC0_ekf3*100)) %) ───")

# ── Build true cycling trajectory ─────────────────────────────
t3_list  = [0.0]
x3_list  = [Float64[SoC_low * p.Q_nom, 0.0, 0.0]]
I3_list  = [I_chg]                   # current at t = 0 (start charging)

SoC_now = SoC_low
V1_now  = 0.0
V2_now  = 0.0

for cyc in 1:N_cycles
    global SoC_now, V1_now, V2_now

    # ── Charge phase: SoC_low → SoC_high ─────────────────────
    headroom  = (SoC_high - SoC_now + 0.05) * p.Q_nom / I_1C
    sol_chg   = simulate(t -> -I_1C, (0.0, headroom), p;
                         SoC0 = SoC_now, V1_0 = V1_now, V2_0 = V2_now, ocv_fn=ocv_lfp)

    for t_i in dt:dt:sol_chg.t[end]
        x_i   = sol_chg(t_i)
        soc_i = x_i[1] / p.Q_nom
        push!(t3_list, t3_list[end] + dt)
        push!(x3_list, collect(x_i))
        push!(I3_list, -I_1C)
        soc_i >= SoC_high && break
    end

    x_end   = x3_list[end]
    SoC_now = x_end[1] / p.Q_nom
    V1_now  = x_end[2] / C1(SoC_now, p.T)
    V2_now  = x_end[3] / C2(SoC_now, p.T)

    # ── Discharge phase: SoC_high → SoC_low ──────────────────
    headroom  = (SoC_now - SoC_low + 0.05) * p.Q_nom / I_1C
    sol_dis   = simulate(t -> I_1C, (0.0, headroom), p;
                         SoC0 = SoC_now, V1_0 = V1_now, V2_0 = V2_now, ocv_fn=ocv_lfp)

    for t_i in dt:dt:sol_dis.t[end]
        x_i   = sol_dis(t_i)
        soc_i = x_i[1] / p.Q_nom
        push!(t3_list, t3_list[end] + dt)
        push!(x3_list, collect(x_i))
        push!(I3_list, I_1C)
        soc_i <= SoC_low && break
    end

    x_end   = x3_list[end]
    SoC_now = x_end[1] / p.Q_nom
    V1_now  = x_end[2] / C1(SoC_now, p.T)
    V2_now  = x_end[3] / C2(SoC_now, p.T)
end

t3       = collect(Float64, t3_list)
x3_true  = x3_list
SoC3_true = [x[1] / p.Q_nom for x in x3_true]
I3_true  = collect(Float64, I3_list)
N3       = length(t3)

Vt3_true = [terminal_voltage(x3_true[k], I3_true[k], p; ocv_fn=ocv_lfp)
            for k in 1:N3]
Pt3_true = [terminal_power(x3_true[k], I3_true[k], p; ocv_fn=ocv_lfp)
            for k in 1:N3]

println("  trajectory length : $(N3) samples  ",
        "($(round(t3[end]/60; digits=1)) min)")
println("  SoC range         : ",
        "$(round(minimum(SoC3_true)*100; digits=1))–",
        "$(round(maximum(SoC3_true)*100; digits=1)) %")

# ── Noisy measurements for Scenario 3 ────────────────────────
V3_meas = Vt3_true .+ σ_V .* randn(N3)

noise_I3 = σ_I .* randn(N3)
I3_meas  = I3_true .+ noise_I3
V3_meas_for_power = Vt3_true .+ σ_V .* randn(N3)
P3_meas  = V3_meas_for_power .* I3_meas

R3_power = [I3_meas[k]^2 * σ_V^2 + V3_meas_for_power[k]^2 * σ_I^2
            for k in 1:N3]

# ── Run EKF — Scenario 3 ─────────────────────────────────────
ekf_V3 = run_ekf(t3, V3_meas, I3_true, p;
    x0             = make_x0(SoC0_ekf3),
    P0             = P0_unknown,
    Q              = Q_ekf,
    R              = R_voltage,
    measurement_fn = terminal_voltage,
    ocv_fn = ocv_lfp,
)

ekf_P3 = run_ekf(t3, P3_meas, I3_meas, p;
    x0             = make_x0(SoC0_ekf3),
    P0             = P0_unknown,
    Q              = Q_ekf,
    R              = R3_power,
    measurement_fn = terminal_power,
    ocv_fn = ocv_lfp,
)

println("  Voltage EKF — final SoC: ",
        "$(round(ekf_V3.SoC_est[end]*100; digits=2)) %")
println("  Power   EKF — final SoC: ",
        "$(round(ekf_P3.SoC_est[end]*100; digits=2)) %")
println("  True          final SoC: ",
        "$(round(SoC3_true[end]*100; digits=2)) %")

# ── SoC error [%] ────────────────────────────────────────────
err_V3 = (ekf_V3.SoC_est .- SoC3_true) .* 100
err_P3 = (ekf_P3.SoC_est .- SoC3_true) .* 100

t3_min = t3 ./ 60.0

# ── Plot: Scenario 3 ─────────────────────────────────────────
p3_soc = plot(t3_min, SoC3_true .* 100;
    label="True", lw=2, color=:black, ls=:dash,
    ylabel="SoC  [%]",
    title="Scenario 3 — $(N_cycles)-cycle $(Int(SoC_low*100))–" *
          "$(Int(SoC_high*100)) % (EKF starts $(Int(SoC0_ekf3*100)) %)",
    legend=:bottomright)
plot!(p3_soc, t3_min, ekf_V3.SoC_est .* 100;
    label="EKF (voltage)", lw=1.5, color=:steelblue)
plot!(p3_soc, t3_min, ekf_P3.SoC_est .* 100;
    label="EKF (power)", lw=1.5, color=:firebrick)

p3_err = plot(t3_min, err_V3;
    label="Voltage", lw=1.5, color=:steelblue,
    ylabel="SoC error  [%]",
    xlabel="Time  [min]",
    legend=:topright)
plot!(p3_err, t3_min, err_P3;
    label="Power", lw=1.5, color=:firebrick)
hline!(p3_err, [0.0]; color=:gray, ls=:dot, label="")

fig3 = plot(p3_soc, p3_err;
    layout=(2, 1), size=(1000, 700), link=:x,
    left_margin=5Plots.mm, bottom_margin=3Plots.mm)

display(fig3)

out_png3 = joinpath(@__DIR__, "ekf_soc_tracking_cycling.png")
savefig(fig3, out_png3)
println("\nSaved: $(basename(out_png3))")

# ── RMSE summary (all scenarios) ─────────────────────────────
println("\n─── RMSE summary [% SoC] ───")
println("  Scenario 1 — Voltage: $(round(rmse(err_V1); digits=4)) %")
println("  Scenario 1 — Power:   $(round(rmse(err_P1); digits=4)) %")
println("  Scenario 2 — Voltage: $(round(rmse(err_V2); digits=4)) %")
println("  Scenario 2 — Power:   $(round(rmse(err_P2); digits=4)) %")
println("  Scenario 3 — Voltage: $(round(rmse(err_V3); digits=4)) %")
println("  Scenario 3 — Power:   $(round(rmse(err_P3); digits=4)) %")
