# ============================================================
#  Port-Hamiltonian formulation of the 2nd-order Li-ion ECM
# ============================================================
#
# State vector   x = [q,  q₁,  q₂]  ∈ ℝ³
#   q   = remaining charge [C]        SoC = q / Q_nom
#   q₁  = charge on C₁ [C]           V₁  = q₁ / C₁(SoC,T)
#   q₂  = charge on C₂ [C]           V₂  = q₂ / C₂(SoC,T)
#
# Hamiltonian
#   H(x) = ∫₀^{q/Q} OCV(s)·Q_nom ds  +  q₁²/(2C₁)  +  q₂²/(2C₂)
#
# Co-energy (effort) variables  e = ∇H
#   e₁ = ∂H/∂q  = OCV(SoC)
#   e₂ = ∂H/∂q₁ = V₁
#   e₃ = ∂H/∂q₂ = V₂
#
# PH dynamics
#   ẋ = (J − R) e  +  g u
#
#   J  = 0₃ₓ₃          (no conservative inter-state coupling in ECM)
#   R  = diag(0, 1/R₁, 1/R₂)          symmetric, positive semi-definite ✓
#   g  = [−1, 1, 1]ᵀ
#   u  = I_load [A]     (positive = discharge)
#
# Port (collocated) output
#   y = gᵀ e = −OCV + V₁ + V₂        satisfies  dH/dt = u·y − eᵀRe
#
# Physical terminal voltage
#   V_t = OCV − V₁ − V₂ − R₀·I  =  −y − R₀·u
#
# Power balance verification
#   dH/dt = u·y − eᵀRe
#         = (−OCV + V₁ + V₂)·I  −  (V₁²/R₁ + V₂²/R₂)
#         = −V_t·I − R₀·I²      −  V₁²/R₁ − V₂²/R₂        ✓

# -----------------------------------------------------------
#  Hamiltonian
# -----------------------------------------------------------

"""
    hamiltonian(x, p::BatteryParams; ocv_fn=ocv)

Stored energy H [J] of the PH system at state `x = [q, q₁, q₂]`.

The chemical part is evaluated by numerical integration of `ocv_fn(SoC)·Q_nom`
from 0 to SoC.  Defaults to [`ocv`](@ref); pass [`ocv_lfp`](@ref) for an LFP
open-circuit curve with the same RC model.
"""
function hamiltonian(x::AbstractVector, p::BatteryParams; ocv_fn=ocv)
    q, q1, q2 = x[1], x[2], x[3]
    SoC = q / p.Q_nom
    T   = p.T

    # Chemical / open-circuit energy: ∫₀^SoC OCV(s)·Q_nom ds
    H_chem, _ = quadgk(s -> ocv_fn(s) * p.Q_nom, 0.0, clamp(SoC, 0.0, 1.0);
                       rtol=1e-6)

    # Electrostatic energy stored in RC capacitors
    c1 = C1(SoC, T)
    c2 = C2(SoC, T)
    H_RC = q1^2 / (2*c1) + q2^2 / (2*c2)

    return H_chem + H_RC
end

# -----------------------------------------------------------
#  Co-energy gradient  e = ∇H
# -----------------------------------------------------------

"""
    grad_hamiltonian(x, p::BatteryParams; ocv_fn=ocv) -> (e_q, V₁, V₂)

Effort variables (co-energy gradient) for state `x = [q, q₁, q₂]`.

Returns a 3-tuple: `(OCV(SoC), V₁, V₂)`.  Use `ocv_fn=ocv_lfp` for LFP chemistry.
"""
function grad_hamiltonian(x::AbstractVector, p::BatteryParams; ocv_fn=ocv)
    q, q1, q2 = x[1], x[2], x[3]
    SoC = q / p.Q_nom
    T   = p.T

    e_q  = ocv_fn(SoC)         # ∂H/∂q  = OCV(SoC)
    V1   = q1 / C1(SoC, T)    # ∂H/∂q₁ = V₁
    V2   = q2 / C2(SoC, T)    # ∂H/∂q₂ = V₂

    return (e_q, V1, V2)
end

# -----------------------------------------------------------
#  PH matrices  (parameter-dependent, evaluated at current state)
# -----------------------------------------------------------

"""
    ph_matrices(x, p::BatteryParams) -> (J, R, g)

Return the PH interconnection matrix `J`, dissipation matrix `R`,
and input vector `g` evaluated at the current state `x`.

All returned as plain Julia objects:
- `J` : 3×3 `Matrix{Float64}` (zero — no conservative coupling)
- `R` : 3×3 `Matrix{Float64}` (diagonal dissipation)
- `g` : `Vector{Float64}` of length 3
"""
function ph_matrices(x::AbstractVector, p::BatteryParams)
    SoC = clamp(x[1] / p.Q_nom, 0.0, 1.0)
    T   = p.T

    r1 = R1(SoC, T)
    r2 = R2(SoC, T)

    J = zeros(3, 3)
    R = diagm([0.0, 1.0/r1, 1.0/r2])
    g = [-1.0, 1.0, 1.0]

    return J, R, g
end

# -----------------------------------------------------------
#  Physical output: terminal voltage
# -----------------------------------------------------------

"""
    terminal_voltage(x, I, p::BatteryParams; ocv_fn=ocv) -> V_t [V]

Terminal voltage [V] of the cell.

    V_t = OCV(SoC) − V₁ − V₂ − R₀(SoC,T) · I

Positive `I` = discharge convention.  Pass `ocv_fn=ocv_lfp` for LFP OCV.
"""
function terminal_voltage(x::AbstractVector, I::Real, p::BatteryParams; ocv_fn=ocv)
    SoC = clamp(x[1] / p.Q_nom, 0.0, 1.0)
    e_q, V1, V2 = grad_hamiltonian(x, p; ocv_fn=ocv_fn)
    r0 = R0(SoC, p.T)
    return e_q - V1 - V2 - r0 * I
end

# -----------------------------------------------------------
#  ODE right-hand side  ẋ = (J − R) e + g u
# -----------------------------------------------------------

"""
    battery_ode!(dx, x, p, t)

In-place ODE function compatible with OrdinaryDiffEq.jl.

`p` must be a `NamedTuple` with fields:
- `params  :: BatteryParams`
- `current :: Function`  — `I(t)` returning discharge current [A]

Optional:
- `ocv_fn` — open-circuit voltage `SoC -> V` (defaults to [`ocv`](@ref); use [`ocv_lfp`](@ref) for LFP).

State layout: `x = [q, q₁, q₂]`.
"""
function battery_ode!(dx::AbstractVector, x::AbstractVector, p, t::Real)
    bp  = p.params
    I   = p.current(t)
    ocv_fn = get(p, :ocv_fn, ocv)

    _, R, g = ph_matrices(x, bp)

    e = collect(grad_hamiltonian(x, bp; ocv_fn=ocv_fn))   # [OCV, V₁, V₂]

    # ẋ = −R·e + g·I    (J = 0)
    dx .= -R * e .+ g .* I
    return nothing
end

# ============================================================
#  Voltage-input Port-Hamiltonian formulation
# ============================================================
#
# When the terminal voltage V_t is the input (u = V_t) and current
# is the output (y = I), we invert the resistive port relation.
#
# From the current-driven model:
#   V_t = OCV − V₁ − V₂ − R₀·I  =  −gᵀe − R₀·I
#
# Solving for I:
#   I  = −(gᵀe + V_t) / R₀
#
# Substituting into ẋ = −R·e + g·I:
#   ẋ = −(R + g·gᵀ/R₀)·e + (−g/R₀)·V_t
#     ≡ −R_v·e + g_v·V_t                       (J_v = 0)
#
# where
#   R_v = R + g·gᵀ/R₀    (augmented dissipation, symmetric PSD ✓)
#   g_v = −g / R₀         (voltage input map)
#
# Collocated current output (with feedthrough):
#   I = g_vᵀ·e + D·V_t
#     = −(gᵀ/R₀)·e − (1/R₀)·V_t
#
# Explicit form:  I = (OCV − V₁ − V₂ − V_t) / R₀
#
# Power balance (identical physics, different port representation):
#   dH/dt = −V_t·I − R₀·I² − V₁²/R₁ − V₂²/R₂
#         = eᵀ(−R_v·e + g_v·V_t)               ✓
# ============================================================

# -----------------------------------------------------------
#  Voltage-input PH matrices
# -----------------------------------------------------------

"""
    ph_matrices_voltage(x, p::BatteryParams) -> (J_v, R_v, g_v, D)

Return the Port-Hamiltonian matrices for the **voltage-input** formulation
at state `x`.

The dynamics are:
    ẋ = (J_v − R_v)·∇H + g_v·V_t
    I = g_vᵀ·∇H + D·V_t

where:
- `J_v` : 3×3 skew-symmetric interconnection matrix (zero for this ECM)
- `R_v` : 3×3 augmented dissipation matrix  `R + g·gᵀ/R₀`  (symmetric PSD)
- `g_v` : input vector `−g/R₀`
- `D`   : scalar feedthrough `−1/R₀`

See also: [`ph_matrices`](@ref) for the current-input formulation.
"""
function ph_matrices_voltage(x::AbstractVector, p::BatteryParams)
    SoC = clamp(x[1] / p.Q_nom, 0.0, 1.0)
    T   = p.T

    r0 = R0(SoC, T)
    r1 = R1(SoC, T)
    r2 = R2(SoC, T)

    g = [-1.0, 1.0, 1.0]

    J_v = zeros(3, 3)
    R_base = diagm([0.0, 1.0/r1, 1.0/r2])
    R_v = R_base + (1.0/r0) .* (g * g')   # R + g·gᵀ/R₀
    g_v = -g ./ r0                         # −g/R₀
    D   = -1.0 / r0                        # feedthrough

    return J_v, R_v, g_v, D
end

# -----------------------------------------------------------
#  Algebraic current output  I(x, V_t, p)
# -----------------------------------------------------------

"""
    battery_current(x, Vt, p::BatteryParams) -> I [A]

Compute the terminal current [A] for state `x` and applied terminal
voltage `Vt` [V].

    I = (OCV(SoC) − V₁ − V₂ − Vt) / R₀(SoC, T)

Positive `I` = discharge convention (consistent with `terminal_voltage`).
"""
function battery_current(x::AbstractVector, Vt::Real, p::BatteryParams; ocv_fn=ocv)
    SoC    = clamp(x[1] / p.Q_nom, 0.0, 1.0)
    e_q, V1, V2 = grad_hamiltonian(x, p; ocv_fn=ocv_fn)
    r0 = R0(SoC, p.T)
    return (e_q - V1 - V2 - Vt) / r0
end

# -----------------------------------------------------------
#  Voltage-driven ODE  ẋ = −R_v·e + g_v·V_t
# -----------------------------------------------------------

"""
    battery_ode_voltage!(dx, x, p, t)

In-place ODE function for the **voltage-input** PH formulation,
compatible with OrdinaryDiffEq.jl.

`p` must be a `NamedTuple` with fields:
- `params  :: BatteryParams`
- `voltage :: Function`  — `V_t(t)` returning terminal voltage [V]

Optional:
- `ocv_fn` — same as for [`battery_ode!`](@ref).

State layout: `x = [q, q₁, q₂]`.

The dynamics follow `ẋ = −R_v·e + g_v·V_t` where `R_v` and `g_v`
are the voltage-input PH matrices (see [`ph_matrices_voltage`](@ref)).
"""
function battery_ode_voltage!(dx::AbstractVector, x::AbstractVector, p, t::Real)
    bp = p.params
    Vt = p.voltage(t)
    ocv_fn = get(p, :ocv_fn, ocv)

    _, R_v, g_v, _ = ph_matrices_voltage(x, bp)
    e = collect(grad_hamiltonian(x, bp; ocv_fn=ocv_fn))   # [OCV, V₁, V₂]

    # ẋ = −R_v·e + g_v·V_t    (J_v = 0)
    dx .= -R_v * e .+ g_v .* Vt
    return nothing
end
