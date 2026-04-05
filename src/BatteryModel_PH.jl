"""
    BatteryModel_PH

2nd-order Li-ion battery model in Port-Hamiltonian (PH) form.

State vector:  x = [q, q₁, q₂]
  q  = remaining charge [C]  (q = SoC · Q_nom)
  q₁ = charge on capacitor C₁ [C]  (V₁ = q₁/C₁)
  q₂ = charge on capacitor C₂ [C]  (V₂ = q₂/C₂)

Hamiltonian:
  H(x) = ∫₀^SoC OCV(s)·Q_nom ds  +  q₁²/(2C₁)  +  q₂²/(2C₂)

PH structure:
  ẋ = (J − R(SoC,T)) ∇H(x)  +  g · u
  y = gᵀ ∇H(x)               (PH port output, = −V_t − R₀·I)

  J = 0   (no conservative inter-state coupling in the ECM topology)
  R = diag(0,  1/R₁,  1/R₂)
  g = [−1, 1, 1]ᵀ
  u = I  (positive = discharge)

Terminal voltage (physical output):
  V_t = OCV(SoC) − V₁ − V₂ − R₀(SoC,T)·I

Parameters are identified from open literature for a generic NMC/graphite
18650-type cell (≈ 3 Ah). See `params.jl` for references.

Extensions (loaded only when the user brings the dependency):
  - `OrdinaryDiffEq`  → enables `simulate`
  - `Plots`           → enables `plot_results`
"""
module BatteryModel_PH

using LinearAlgebra
using QuadGK
using ForwardDiff


include("params.jl")
include("ph_model.jl")
include("ekf.jl")

export BatteryParams, default_params
export ocv, ocv_lfp, R0, R1, C1, R2, C2
export hamiltonian, grad_hamiltonian, ph_matrices
export terminal_voltage, battery_ode!
export ph_matrices_voltage, battery_current, battery_ode_voltage!
export terminal_power, battery_dynamics, battery_dynamics_voltage
export ekf_predict, ekf_update, run_ekf, EKFResult
export ekf_predict_voltage, run_ekf_voltage

# Stubs — implemented in extensions when OrdinaryDiffEq / Plots are loaded
function simulate end
function simulate_voltage end
function plot_results end
function plot_results_voltage end
function plot_ocv end
export simulate, simulate_voltage, plot_results, plot_results_voltage, plot_ocv

end
