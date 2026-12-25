using SNNModels
using Test
@load_units

# Value of every unit in the base units of the package (cm, ms, kHz, mV, pA, pF, nS, GΩ, uM)
@testset "units" begin
    length_units = (metre => 1e2, meter => 1e2, cm => 1, mm => 1e-1, um => 1e-4, nm => 1e-7, cm2 => 1, m2 => 1e4, um2 => 1e-8, nm2 => 1e-14)
    time_units = (second => 1e3, s => 1e3, ms => 1, Hz => 1e-3, kHz => 1)
    electrical_units = (voltage => 1e3, mV => 1, ampere => 1e12, mA => 1e9, uA => 1e6, μA => 1e6, nA => 1e3, pA => 1,
                        farad => 1e12, uF => 1e6, μF => 1e6, ufarad => 1e6, nF => 1e3, pF => 1,
                        siemens => 1e9, mS => 1e6, msiemens => 1e6, nS => 1, nsiemens => 1, Ω => 1e-9, MΩ => 1e-3, GΩ => 1)
    concentration_units = (M => 1e6, mM => 1e3, uM => 1, nM => 1e-3)
    for (unit, value) in (length_units..., time_units..., electrical_units..., concentration_units...)
        @test unit isa Float32
        @test unit ≈ value rtol = 1e-6
    end
end
