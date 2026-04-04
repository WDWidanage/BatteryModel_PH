# ============================================================
#  Extended Kalman Filter (EKF) for battery SoC tracking
# ============================================================
#
#  Provides a modular EKF implementation that uses ForwardDiff
#  for automatic computation of the state-transition and
#  measurement Jacobians.
#
#  Two measurement models are supported:
#    • Voltage:  z = V_t(x, I, p)
#    • Power:    z = V_t(x, I, p) · I
#
#  The state-transition prediction uses a 4th-order Runge–Kutta
#  discretisation of the battery dynamics.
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
