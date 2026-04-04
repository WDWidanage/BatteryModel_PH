# ============================================================
#  Battery Parameters  —  NMC/graphite 18650-type cell (~3 Ah)
# ============================================================
#
# Sources
# -------
#  OCV curve  : Huria et al. (2012) "Simplified Extended Kalman Filter
#                Observer for SOC Estimation of Commercial Power-Oriented
#                LFP Lithium Battery Cells", SAE Technical Paper 2012-01-0854.
#                Re-fitted here for NMC chemistry.
#
#  ECM params : Schmalstieg, J. et al. (2018) "Full cell parameterization of a
#                high-power lithium-ion battery for a physico-chemical model:
#                Part I", J. Electrochem. Soc. 165(16), A3811.
#                and
#                Plett, G.L. (2015) "Battery Management Systems Vol. I",
#                Artech House — Table 4.1 (NMC 18650 pulse-discharge fit).
#
#  Temperature: Arrhenius scaling follows
#                Hu, X. et al. (2012) "A comparative study of equivalent
#                circuit models for Li-ion batteries", J. Power Sources 198,
#                pp. 359–367.

"""
    BatteryParams

Immutable container for cell-level constants.

Fields
------
- `Q_nom`  : nominal capacity [C]  (default 3 Ah = 10 800 C)
- `T`      : cell temperature [K]  (used in parameter functions)
"""
struct BatteryParams
    Q_nom :: Float64   # nominal capacity [C]
    T     :: Float64   # temperature [K]
end

"""
    default_params(; Q_Ah=3.0, T_C=25.0)

Return `BatteryParams` with sensible defaults (3 Ah NMC, 25 °C).
"""
default_params(; Q_Ah=3.0, T_C=25.0) = BatteryParams(Q_Ah * 3600.0, T_C + 273.15)

# -----------------------------------------------------------
#  OCV(SoC)  —  valid for SoC ∈ [0, 1]
# -----------------------------------------------------------
# Exponential + polynomial fit for NMC/graphite chemistry.
# Reproduces the flat mid-SoC plateau and steep low-SoC drop.
#
#   OCV(z) = a₀·exp(a₁·z) + a₂ + a₃·z + a₄·z² + a₅·z³  [V]
#
const _OCV_A0 = -1.031
const _OCV_A1 = -35.0
const _OCV_A2 =  3.685
const _OCV_A3 =  0.2156
const _OCV_A4 = -0.1178
const _OCV_A5 =  0.3201

"""
    ocv(SoC)

Open-circuit voltage [V] as a function of state of charge SoC ∈ [0,1].
Fit for NMC/graphite chemistry (Huria et al. 2012, re-parameterised).
"""
function ocv(SoC::Real)
    z = clamp(float(SoC), 0.0, 1.0)
    return _OCV_A0 * exp(_OCV_A1 * z) +
           _OCV_A2 +
           _OCV_A3 * z +
           _OCV_A4 * z^2 +
           _OCV_A5 * z^3
end

# -----------------------------------------------------------
#  OCV_LFP(SoC)  —  valid for SoC ∈ [0, 1]
# -----------------------------------------------------------
# Sigmoid-based fit for LiFePO₄/graphite (LFP) chemistry.
# Captures the wide flat plateau (~3.3 V) and staging transitions
# characteristic of LFP cells.
#
#   OCV(z) = K₀ + Σᵢ Kᵢ σ(αᵢ, βᵢ, z) + K₅·z
#   σ(α,β,z) = 1 / (1 + exp(α·(z − β)))
#
# Source: Weng, C., Sun, J. & Peng, H. (2014) "A Unified
#         Open-Circuit-Voltage Model of Lithium-Ion Batteries
#         for State-of-Charge Estimation and State-of-Health
#         Monitoring", J. Power Sources 258, pp. 228–237.
#         Table 3 — Model #6, A123 APR18650M1A LFP cell.
#
const _LFP_K0 =  3.4002
const _LFP_K1 =  0.0080
const _LFP_K2 =  0.0785
const _LFP_K3 = -0.2150
const _LFP_K4 = -1.3032
const _LFP_K5 =  0.0891
const _LFP_α1 = -14.0
const _LFP_α2 = -18.0
const _LFP_α3 =  28.0
const _LFP_α4 =  40.0
const _LFP_β1 =  0.50
const _LFP_β2 =  0.19

"""
    ocv_lfp(SoC)

Open-circuit voltage [V] as a function of state of charge SoC ∈ [0,1].
Sigmoid-based fit for LiFePO₄/graphite (LFP) chemistry (Weng et al. 2014).

The model uses four sigmoids to capture the staging transitions at the
graphite anode and the characteristic wide flat plateau (~3.3 V) of LFP
cells.  Fitted to A123 APR18650M1A data.
"""
function ocv_lfp(SoC::Real)
    z = clamp(float(SoC), 0.0, 1.0)
    return _LFP_K0 +
           _LFP_K1 / (1.0 + exp(_LFP_α1 * (z - _LFP_β1))) +
           _LFP_K2 / (1.0 + exp(_LFP_α2 * (z - _LFP_β2))) +
           _LFP_K3 / (1.0 + exp(_LFP_α3 * (z - 1.0))) +
           _LFP_K4 / (1.0 + exp(_LFP_α4 * z)) +
           _LFP_K5 * z
end

# -----------------------------------------------------------
#  Arrhenius temperature scaling helper
# -----------------------------------------------------------
const _T_REF = 298.15   # 25 °C [K]

@inline function _arrhenius(Ea_over_R::Float64, T::Float64)
    return exp(Ea_over_R * (1.0/_T_REF - 1.0/T))
end

# -----------------------------------------------------------
#  R₀(SoC, T) — ohmic / contact resistance  [Ω]
# -----------------------------------------------------------
# Reference value at SoC=1, T=25 °C: ~8 mΩ (Schmalstieg 2018, Table II).
# SoC dependence: rises sharply at low SoC (SEI growth, lithium plating).
# Temperature dependence: Arrhenius, Ea/R ≈ 4 200 K  (Hu et al. 2012).
"""
    R0(SoC, T)

Series (ohmic) resistance [Ω] as a function of SoC ∈ [0,1] and temperature T [K].
"""
function R0(SoC::Real, T::Real)
    R0_ref = 0.008                        # [Ω]  at SoC=1, 25 °C
    SoC_factor = 1.0 + 0.35*exp(-8.0*clamp(float(SoC), 0.0, 1.0)) +
                       0.15*(1.0 - clamp(float(SoC), 0.0, 1.0))^3
    return R0_ref * _arrhenius(4200.0, float(T)) * SoC_factor
end

# -----------------------------------------------------------
#  R₁(SoC, T),  C₁(SoC, T)  — fast RC branch (τ₁ ≈ 10–60 s)
# -----------------------------------------------------------
# Captures charge-transfer / double-layer at graphite anode.
# R₁_ref ≈ 5 mΩ, τ₁_ref = R₁·C₁ ≈ 30 s  →  C₁_ref ≈ 6 000 F.
# Temperature: Ea/R ≈ 5 500 K (Hu et al. 2012).
# SoC: peaks near low SoC due to reduced active surface.
"""
    R1(SoC, T)

Resistance of the fast RC branch [Ω].
"""
function R1(SoC::Real, T::Real)
    R1_ref = 0.005
    z = clamp(float(SoC), 0.0, 1.0)
    SoC_factor = 1.0 + 0.6*exp(-7.0*z) + 0.1*(1.0 - z)^2
    return R1_ref * _arrhenius(5500.0, float(T)) * SoC_factor
end

"""
    C1(SoC, T)

Capacitance of the fast RC branch [F].
"""
function C1(SoC::Real, T::Real)
    C1_ref = 6000.0              # [F]  →  τ₁ = R₁·C₁ ≈ 30 s at ref. point
    z = clamp(float(SoC), 0.0, 1.0)
    SoC_factor = 1.0 + 0.25*sin(π * z)   # gentle peak at mid-SoC
    T_factor   = 1.0 + 0.004*(float(T) - _T_REF)
    return C1_ref * SoC_factor * T_factor
end

# -----------------------------------------------------------
#  R₂(SoC, T),  C₂(SoC, T)  — slow RC branch (τ₂ ≈ 200–600 s)
# -----------------------------------------------------------
# Captures solid-diffusion / concentration polarisation.
# R₂_ref ≈ 3 mΩ, τ₂_ref ≈ 300 s  →  C₂_ref ≈ 100 000 F.
# Temperature: stronger Ea/R ≈ 6 500 K (diffusion-limited).
"""
    R2(SoC, T)

Resistance of the slow RC branch [Ω].
"""
function R2(SoC::Real, T::Real)
    R2_ref = 0.003
    z = clamp(float(SoC), 0.0, 1.0)
    SoC_factor = 1.0 + 0.5*exp(-6.0*z) + 0.15*(1.0 - z)^2
    return R2_ref * _arrhenius(6500.0, float(T)) * SoC_factor
end

"""
    C2(SoC, T)

Capacitance of the slow RC branch [F].
"""
function C2(SoC::Real, T::Real)
    C2_ref = 100_000.0           # [F]  →  τ₂ = R₂·C₂ ≈ 300 s at ref. point
    z = clamp(float(SoC), 0.0, 1.0)
    SoC_factor = 1.0 + 0.2*sin(π * z)
    T_factor   = 1.0 + 0.003*(float(T) - _T_REF)
    return C2_ref * SoC_factor * T_factor
end
