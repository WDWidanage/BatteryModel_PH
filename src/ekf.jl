# ============================================================
#  Extended Kalman Filter (EKF) for battery SoC tracking
# ============================================================
#
#  Provides a modular EKF implementation that uses ForwardDiff
#  for automatic computation of the state-transition and
#  measurement Jacobians.
#
#  Two port representations are supported:
#
#  Current-input (standard):
#    • Input  : measured current  I
#    • Outputs: terminal voltage  V_t(x, I, p)
#               terminal power    P_t(x, I, p) = V_t · I
#    → use  run_ekf  with  measurement_fn = terminal_voltage
#                                         or terminal_power
#
#  Voltage-input (dual PH port):
#    • Input  : measured voltage  V_t
#    • Output : terminal current  I(x, V_t, p)
#    → use  run_ekf_voltage  with  measurement_fn = battery_current
#    This formulation amplifies the SoC sensitivity by 1/R₀,
#    which is particularly beneficial for flat-OCV chemistries
#    such as LFP.
#
#  Both use a 4th-order Runge–Kutta discretisation of the
#  respective battery dynamics.
# ============================================================

# -----------------------------------------------------------
#  Terminal power
# -----------------------------------------------------------

"""
    terminal_power(x, I, p::BatteryParams; ocv_fn=ocv) -> P_t [W]

Terminal power [W] of the cell:  `P_t = V_t · I`.

Sign convention follows `terminal_voltage`: positive `I` = discharge,
so `P_t > 0` during discharge and `P_t < 0` during charge.
"""
function terminal_power(x::AbstractVector, I::Real, p::BatteryParams; ocv_fn=ocv)
    return terminal_voltage(x, I, p; ocv_fn=ocv_fn) * I
end

# -----------------------------------------------------------
#  AD-friendly battery dynamics  (functional, non-mutating)
# -----------------------------------------------------------

"""
    battery_dynamics(x, I, p::BatteryParams; ocv_fn=ocv) -> dx [3-vector]

Non-mutating form of the battery ODE right-hand side, suitable for
automatic differentiation with ForwardDiff.

Returns `dx/dt = -R·e + g·I` as a freshly allocated vector.
"""
function battery_dynamics(x::AbstractVector, I::Real, p::BatteryParams; ocv_fn=ocv)
    SoC = x[1] / p.Q_nom
    T   = p.T

    c1 = C1(SoC, T);  c2 = C2(SoC, T)
    V1 = x[2] / c1
    V2 = x[3] / c2

    r1 = R1(SoC, T);  r2 = R2(SoC, T)

    # ẋ = −R·e + g·I   with  R = diag(0, 1/R₁, 1/R₂),  g = [−1, 1, 1]
    return [
        -I,
        -V1 / r1 + I,
        -V2 / r2 + I,
    ]
end

# -----------------------------------------------------------
#  RK4 state-transition map
# -----------------------------------------------------------

"""
    _rk4_step(x, I, dt, p; ocv_fn) -> x_next

Single RK4 integration step of `battery_dynamics` over interval `dt`.
"""
function _rk4_step(x::AbstractVector, I::Real, dt::Real,
                   p::BatteryParams; ocv_fn=ocv)
    f(xx) = battery_dynamics(xx, I, p; ocv_fn=ocv_fn)
    k1 = f(x)
    k2 = f(x + (dt/2) * k1)
    k3 = f(x + (dt/2) * k2)
    k4 = f(x + dt * k3)
    return x + (dt/6) * (k1 + 2k2 + 2k3 + k4)
end

# -----------------------------------------------------------
#  EKF predict step
# -----------------------------------------------------------

"""
    ekf_predict(x, P, I, dt, p, Q; ocv_fn=ocv) -> (x_pred, P_pred)

Prediction (time-update) step of the Extended Kalman Filter.

- `x`  : current state estimate  [q, q₁, q₂]
- `P`  : current error covariance (3×3)
- `I`  : applied current [A]  (positive = discharge)
- `dt` : time step [s]
- `p`  : `BatteryParams`
- `Q`  : process-noise covariance (3×3)

The state-transition Jacobian `F = ∂f/∂x` is computed via
`ForwardDiff.jacobian`.
"""
function ekf_predict(x::AbstractVector, P::AbstractMatrix,
                     I::Real, dt::Real,
                     p::BatteryParams, Q::AbstractMatrix;
                     ocv_fn=ocv)
    x_pred = _rk4_step(x, I, dt, p; ocv_fn=ocv_fn)

    F = ForwardDiff.jacobian(
        xx -> _rk4_step(xx, I, dt, p; ocv_fn=ocv_fn), x)

    P_pred = F * P * F' + Q
    return (x_pred, P_pred)
end

# -----------------------------------------------------------
#  EKF update step
# -----------------------------------------------------------

"""
    ekf_update(x, P, z, I, p, h_fn, R; ocv_fn=ocv)
        -> (x_upd, P_upd, innovation, K)

Measurement-update step of the Extended Kalman Filter (scalar
measurement).

- `x`    : predicted state estimate
- `P`    : predicted error covariance (3×3)
- `z`    : scalar measurement (voltage [V] or power [W])
- `I`    : applied current [A]
- `p`    : `BatteryParams`
- `h_fn` : measurement function  `h(x, I, p; ocv_fn) -> scalar`
- `R`    : measurement-noise variance (scalar)

The measurement Jacobian `H = ∂h/∂x` (row vector) is computed
via `ForwardDiff.gradient`.

Covariance is updated with the Joseph form for numerical stability.
"""
function ekf_update(x::AbstractVector, P::AbstractMatrix,
                    z::Real, I_app::Real,
                    p::BatteryParams,
                    h_fn, R::Real;
                    ocv_fn=ocv)
    z_pred = h_fn(x, I_app, p; ocv_fn=ocv_fn)

    H = ForwardDiff.gradient(
        xx -> h_fn(xx, I_app, p; ocv_fn=ocv_fn), x)   # length-3 vector

    innovation = z - z_pred
    S  = dot(H, P * H) + R          # scalar innovation variance
    K  = (P * H) / S                 # 3-element Kalman gain

    x_upd = x + K * innovation

    # Joseph-form covariance update
    I3   = Matrix{Float64}(LinearAlgebra.I, 3, 3)
    KH   = K * H'                    # 3×3
    ImKH = I3 - KH
    P_upd = ImKH * P * ImKH' + (R * K) * K'

    return (x_upd, P_upd, innovation, K)
end

# -----------------------------------------------------------
#  Result container
# -----------------------------------------------------------

"""
    EKFResult

Container returned by [`run_ekf`](@ref).

Fields
------
- `t`           : time vector [s]
- `x_est`       : state estimates  (`Vector{Vector{Float64}}`)
- `P`           : covariance history (`Vector{Matrix{Float64}}`)
- `SoC_est`     : estimated SoC trajectory
- `innovations` : measurement innovations (residuals)
"""
struct EKFResult
    t           :: Vector{Float64}
    x_est       :: Vector{Vector{Float64}}
    P           :: Vector{Matrix{Float64}}
    SoC_est     :: Vector{Float64}
    innovations :: Vector{Float64}
end

# -----------------------------------------------------------
#  Main EKF loop
# -----------------------------------------------------------

"""
    run_ekf(t, z, I_input, p; x0, P0, Q, R, measurement_fn, ocv_fn=ocv)
        -> EKFResult

Run the Extended Kalman Filter over a measurement sequence.

Arguments
---------
- `t`        : time vector [s] of length `N`  (uniform spacing assumed)
- `z`        : measurement vector of length `N`  (voltage [V] or power [W])
- `I_input`  : current vector of length `N` [A]  (positive = discharge)
- `p`        : `BatteryParams`

Keyword arguments
-----------------
- `x0`             : initial state estimate `[q₀, q₁₀, q₂₀]`
- `P0`             : initial error covariance (3×3)
- `Q`              : process-noise covariance (3×3)
- `R`              : measurement-noise variance (scalar), or a vector of
                     length `N` for time-varying noise (e.g. power case)
- `measurement_fn` : `h(x, I, p; ocv_fn) -> scalar`
                     — use `terminal_voltage` or `terminal_power`
- `ocv_fn`         : OCV curve (default [`ocv`](@ref))
"""
function run_ekf(t::AbstractVector, z::AbstractVector,
                 I_input::AbstractVector, p::BatteryParams;
                 x0::AbstractVector,
                 P0::AbstractMatrix,
                 Q::AbstractMatrix,
                 R::Union{Real, AbstractVector},
                 measurement_fn,
                 ocv_fn=ocv)
    N  = length(t)
    nx = length(x0)
    I3 = Matrix{Float64}(LinearAlgebra.I, nx, nx)

    x_hist  = Vector{Vector{Float64}}(undef, N)
    P_hist  = Vector{Matrix{Float64}}(undef, N)
    SoC_hist = Vector{Float64}(undef, N)
    innov   = Vector{Float64}(undef, N)

    x_k = float.(x0)
    P_k = float.(P0)

    x_hist[1]  = copy(x_k)
    P_hist[1]  = copy(P_k)
    SoC_hist[1] = x_k[1] / p.Q_nom
    innov[1]   = z[1] - measurement_fn(x_k, I_input[1], p; ocv_fn=ocv_fn)

    for k in 2:N
        dt  = t[k] - t[k-1]
        I_k = I_input[k-1]
        R_k = R isa AbstractVector ? R[k] : R

        # — Predict —
        x_pred, P_pred = ekf_predict(x_k, P_k, I_k, dt, p, Q;
                                     ocv_fn=ocv_fn)

        # — Update —
        z_pred = measurement_fn(x_pred, I_input[k], p; ocv_fn=ocv_fn)
        H = ForwardDiff.gradient(
            xx -> measurement_fn(xx, I_input[k], p; ocv_fn=ocv_fn),
            x_pred)

        innovation = z[k] - z_pred
        S = dot(H, P_pred * H) + R_k
        K = (P_pred * H) / S

        x_k = x_pred + K * innovation

        KH   = K * H'
        ImKH = I3 - KH
        P_k  = ImKH * P_pred * ImKH' + (R_k * K) * K'

        x_hist[k]   = copy(x_k)
        P_hist[k]   = copy(P_k)
        SoC_hist[k] = x_k[1] / p.Q_nom
        innov[k]    = innovation
    end

    return EKFResult(collect(Float64, t), x_hist, P_hist, SoC_hist, innov)
end

# ============================================================
#  Voltage-input EKF  (dual PH port representation)
# ============================================================
#
#  In the voltage-input formulation the measured terminal voltage
#  drives the state dynamics, and the terminal current is the
#  measured output used for correction.
#
#  ẋ = −R_v · e + g_v · V_t      (same states  x = [q, q₁, q₂])
#  I = (OCV − V₁ − V₂ − V_t) / R₀   (algebraic current output)
#
#  Because I ∝ 1/R₀, the measurement Jacobian ∂I/∂x is amplified
#  by 1/R₀ relative to ∂V_t/∂x, dramatically improving SoC
#  observability for flat-OCV chemistries (e.g. LFP).
# ============================================================

# -----------------------------------------------------------
#  AD-friendly voltage-input dynamics
# -----------------------------------------------------------

"""
    battery_dynamics_voltage(x, Vt, p::BatteryParams; ocv_fn=ocv) -> dx

Non-mutating form of the voltage-input PH ODE, suitable for
automatic differentiation with ForwardDiff.

The current is computed algebraically from the state and voltage:
`I = (OCV − V₁ − V₂ − V_t) / R₀`, then the dynamics are the
same as the current-input case: `ẋ = −R·e + g·I`.
"""
function battery_dynamics_voltage(x::AbstractVector, Vt::Real,
                                  p::BatteryParams; ocv_fn=ocv)
    SoC = x[1] / p.Q_nom
    T   = p.T

    ocv_val = ocv_fn(SoC)
    c1 = C1(SoC, T);  c2 = C2(SoC, T)
    V1 = x[2] / c1
    V2 = x[3] / c2

    r0 = R0(SoC, T)
    r1 = R1(SoC, T);  r2 = R2(SoC, T)

    I_comp = (ocv_val - V1 - V2 - Vt) / r0

    return [
        -I_comp,
        -V1 / r1 + I_comp,
        -V2 / r2 + I_comp,
    ]
end

# -----------------------------------------------------------
#  RK4 state-transition map  (voltage input)
# -----------------------------------------------------------

"""
    _rk4_step_voltage(x, Vt, dt, p; ocv_fn) -> x_next

Single RK4 integration step of `battery_dynamics_voltage`.
"""
function _rk4_step_voltage(x::AbstractVector, Vt::Real, dt::Real,
                           p::BatteryParams; ocv_fn=ocv)
    f(xx) = battery_dynamics_voltage(xx, Vt, p; ocv_fn=ocv_fn)
    k1 = f(x)
    k2 = f(x + (dt/2) * k1)
    k3 = f(x + (dt/2) * k2)
    k4 = f(x + dt * k3)
    return x + (dt/6) * (k1 + 2k2 + 2k3 + k4)
end

# -----------------------------------------------------------
#  EKF predict step  (voltage input)
# -----------------------------------------------------------

"""
    ekf_predict_voltage(x, P, Vt, dt, p, Q; ocv_fn=ocv)
        -> (x_pred, P_pred)

Prediction step using the **voltage-input** PH dynamics.

Identical interface to [`ekf_predict`](@ref) but the scalar
input `Vt` is the measured terminal voltage [V] rather than the
current.
"""
function ekf_predict_voltage(x::AbstractVector, P::AbstractMatrix,
                             Vt::Real, dt::Real,
                             p::BatteryParams, Q::AbstractMatrix;
                             ocv_fn=ocv)
    x_pred = _rk4_step_voltage(x, Vt, dt, p; ocv_fn=ocv_fn)

    F = ForwardDiff.jacobian(
        xx -> _rk4_step_voltage(xx, Vt, dt, p; ocv_fn=ocv_fn), x)

    P_pred = F * P * F' + Q
    return (x_pred, P_pred)
end

# -----------------------------------------------------------
#  Main EKF loop  (voltage input)
# -----------------------------------------------------------

"""
    run_ekf_voltage(t, z, Vt_input, p; x0, P0, Q, R,
                    measurement_fn=battery_current, ocv_fn=ocv)
        -> EKFResult

Run the EKF with the **voltage-input** PH formulation.

The measured terminal voltage `Vt_input` drives the state
prediction; the measured terminal current `z` is used for the
measurement-update correction.

Arguments
---------
- `t`        : time vector [s] of length `N`
- `z`        : measurement vector (terminal current [A])
- `Vt_input` : measured terminal voltage [V], length `N`
- `p`        : `BatteryParams`

Keyword arguments
-----------------
- `x0`             : initial state estimate
- `P0`             : initial error covariance (3×3)
- `Q`              : process-noise covariance (3×3)
- `R`              : measurement-noise variance (scalar or vector)
- `measurement_fn` : `h(x, Vt, p; ocv_fn) -> scalar`
                     (default [`battery_current`](@ref))
- `ocv_fn`         : OCV curve (default [`ocv`](@ref))
"""
function run_ekf_voltage(t::AbstractVector, z::AbstractVector,
                         Vt_input::AbstractVector, p::BatteryParams;
                         x0::AbstractVector,
                         P0::AbstractMatrix,
                         Q::AbstractMatrix,
                         R::Union{Real, AbstractVector},
                         measurement_fn=battery_current,
                         ocv_fn=ocv)
    N  = length(t)
    nx = length(x0)
    I3 = Matrix{Float64}(LinearAlgebra.I, nx, nx)

    x_hist   = Vector{Vector{Float64}}(undef, N)
    P_hist   = Vector{Matrix{Float64}}(undef, N)
    SoC_hist = Vector{Float64}(undef, N)
    innov    = Vector{Float64}(undef, N)

    x_k = float.(x0)
    P_k = float.(P0)

    x_hist[1]   = copy(x_k)
    P_hist[1]   = copy(P_k)
    SoC_hist[1] = x_k[1] / p.Q_nom
    innov[1]    = z[1] - measurement_fn(x_k, Vt_input[1], p; ocv_fn=ocv_fn)

    for k in 2:N
        dt   = t[k] - t[k-1]
        Vt_k = Vt_input[k-1]
        R_k  = R isa AbstractVector ? R[k] : R

        # — Predict (voltage-input dynamics) —
        x_pred, P_pred = ekf_predict_voltage(x_k, P_k, Vt_k, dt, p, Q;
                                             ocv_fn=ocv_fn)

        # — Update (current measurement) —
        z_pred = measurement_fn(x_pred, Vt_input[k], p; ocv_fn=ocv_fn)
        H = ForwardDiff.gradient(
            xx -> measurement_fn(xx, Vt_input[k], p; ocv_fn=ocv_fn),
            x_pred)

        innovation = z[k] - z_pred
        S = dot(H, P_pred * H) + R_k
        K = (P_pred * H) / S

        x_k = x_pred + K * innovation

        KH   = K * H'
        ImKH = I3 - KH
        P_k  = ImKH * P_pred * ImKH' + (R_k * K) * K'

        x_hist[k]   = copy(x_k)
        P_hist[k]   = copy(P_k)
        SoC_hist[k] = x_k[1] / p.Q_nom
        innov[k]    = innovation
    end

    return EKFResult(collect(Float64, t), x_hist, P_hist, SoC_hist, innov)
end
