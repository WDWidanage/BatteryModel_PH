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
I_1C = 2*p.Q_nom / 3600.0          # 3 A
I_chg = -I_1C                    # negative = charge

# ── Noise parameters ─────────────────────────────────────────
σ_V = 1e-3                       # voltage measurement noise  [V]
σ_I = 1e-3                      # current measurement noise  [A]

# Process noise — low (trust the model)
Q_ekf = diagm([0.1^2, 0.01^2, 0.01^2])

# Initial covariance for known-IC scenario
P0_known = diagm([1.0^2, 0.1^2, 0.1^2])

# Initial covariance for unknown-IC scenario (large SoC uncertainty)
P0_unknown = diagm([(0.20 * p.Q_nom)^2, 0.1^2, 0.1^2])

# ── True model simulation ────────────────────────────────────
SoC0_true = 0.2
soc_ekf = 0.5

sol = simulate(
    t -> I_chg,
    (0.0, 3600.0),
    p;
    SoC0 = SoC0_true,
)

# Resample to uniform dt = 1 s grid
dt    = 1.0
t_ekf = collect(0.0:dt:sol.t[end])
N     = length(t_ekf)

x_true = [sol(t) for t in t_ekf]
SoC_true = [x[1] / p.Q_nom for x in x_true]

I_true = fill(I_chg, N)
Vt_true = [terminal_voltage(x, I_chg, p) for x in x_true]
Pt_true = [terminal_power(x, I_chg, p)   for x in x_true]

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
# evaluated at predicted values each step (approximated here with true values
# for the R vector, updated inside the loop via the EKF-predicted state)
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
)

ekf_P1 = run_ekf(t_ekf, P_meas, I_meas, p;
    x0             = make_x0(SoC0_true),
    P0             = P0_known,
    Q              = Q_ekf,
    R              = R_power,
    measurement_fn = terminal_power,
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
)

ekf_P2 = run_ekf(t_ekf, P_meas, I_meas, p;
    x0             = make_x0(soc_ekf),
    P0             = P0_unknown,
    Q              = Q_ekf,
    R              = R_power,
    measurement_fn = terminal_power,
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

# ── Summary statistics ───────────────────────────────────────
println("\n─── RMSE summary [% SoC] ───")
mean(v) = sum(v) / length(v)
rmse(e) = sqrt(mean(e .^ 2))

println("  Scenario 1 — Voltage: $(round(rmse(err_V1); digits=4)) %")
println("  Scenario 1 — Power:   $(round(rmse(err_P1); digits=4)) %")
println("  Scenario 2 — Voltage: $(round(rmse(err_V2); digits=4)) %")
println("  Scenario 2 — Power:   $(round(rmse(err_P2); digits=4)) %")
