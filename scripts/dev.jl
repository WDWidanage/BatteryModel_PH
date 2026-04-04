# Interactive dev REPL with Revise (reloads changed source on `using` / re-run).
#
#   julia -i --project=. dev.jl
#
# Then edit files under `src/` and re-execute code; Revise tracks changes.

using Pkg
Pkg.activate(@__DIR__)

using Revise
using BatteryModel_PH

println("Revise + BatteryModel_PH ready  (project: $(@__DIR__))")
