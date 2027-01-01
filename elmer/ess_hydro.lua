-- ##########################################################################
-- Basal hydrology for [elmer] thermal = "elmerstreams" (ElmerStreams Marine_Term): the water-sheet parameters
-- of Marine_Term/parameters.lua and the functions of Marine_Term/utils.lua it uses, copied unchanged (including
-- smoothplus' global k = 10, which overwrites the sheet conductivity k once called: the solver input file has
-- read "#k" by then). Loaded after parameters.lua and ess_utils.lua; getmeltrate here replaces any earlier one.
-- ##########################################################################

-- # parameters (Marine_Term/parameters.lua)
Source = 0.0
k = 0.01 -- sheet conductivity in m^(7/4) kg^(-1/2)
lr = 2 -- cavity spacing in m
hr = 0.1 -- Bedrock bump height in m

N0 = 1 -- Effective pressure constant (MPa) - GUESSED VALUE!
k0 = 4/3 -- Hydraulic conductivity exponent - value from Schoof and Mantelli 2021
D0 = 1e7 -- Hydraulic conductivity constant (??) - GUESSED VALUE!

Ncutepsdiff = 2/3 -- must be >1/3, used for regularisation
eps = 0.001 ---0.01 -- tolerance used in hydraulic conductivity parametrisation
Ncut = eps + Ncutepsdiff --0.001 -- tolerance used in hydraulic conductivity parametrisation
Ncoeff = (1/Ncut)*(1/3+((1/18)*(3*(Ncut-eps)-1))^(1/2))  -- for regularisation Ntilde = Ncoeff*N^2 + (1-2*delta*Ncoeff)*N + eps

-- # functions (Marine_Term/utils.lua)
function IfThenElse(condition,t,f)
   if condition then
     return t
   else
     return f
   end
end

function smoothplus(x, eps)
  k = 10
  X = math.log(1+math.exp(k*x))/k
  return X
end

function smoothplusDerivative(x)
  k = 10
  return 1/(1+math.exp(k*x))
end

-- ESS: ess_N_hr_over_h = 1 (set by ess/elmer.py: [elmer] sheet_n = "hr_over_h", the default with sheet_solver
-- "cs"): N = N0 hr / sqrt(h^2 + eps^2), positive for every h, tending to 0 only as h grows without bound (the
-- Marine_Term form below reaches 0 at h = hr + ..., goes negative beyond, and its conductivity then diverged at the
-- grounding line: job 31686). h enters as h+ = max(h, 0): an empty or negative sheet has N = N0 hr / eps, so K = 0 and
-- dN/dh = 0 there, and it sends no water anywhere (with h itself, N was even in h and a negative sheet kept draining
-- at the K of +|h|, making water: job 31687). Otherwise the Marine_Term form, unchanged.
ess_N_hr_over_h = ess_N_hr_over_h or 0
-- ESS: ess_Cm (MPa yr; set by ess/elmer.py from [elmer] sheet_melt_n / ESS_SHEET_MELT_N, default 0 = off): the
-- melt-opening term of the hr_over_h N, N = (N0 hr + Cm m)/sqrt(h+^2 + eps^2), m the melt rate (getmeltrate; passed as
-- N's fifth argument, dNdh's fifth, d2Ndh2's fourth, dNdm's fourth; nil = 0). The numerator is floored at
-- ess_Cm_floor N0 hr (default 1e-6; ESS_SHEET_MELT_N_FLOOR): strong freezing (Cm m < -N0 hr) would make N < 0, where
-- K(N) grows exponentially and the diffusion -K dN/dh turns backward; with the floor N stays positive and K bounded
-- (K(N -> 0+) = D0 [(ln 2/10)^(-k0) - ...], ~3.5e8 for D0 = 1e7). dNdm (= 0 where floored) is the flux's N_m, used by
-- SheetSolverhwCS (Effective Pressure Melt Derivative) for the -N_m grad m term.
ess_Cm = ess_Cm or 0
ess_Cm_floor = ess_Cm_floor or 1e-6
local function ess_Nnum(N0, hr, m)
  return math.max(N0*hr + ess_Cm*(m or 0), ess_Cm_floor*N0*hr)
end

function dNdm(h, N0, hr, m)
  epsilon = 0.001
  if ess_Cm == 0 or N0*hr + ess_Cm*(m or 0) <= ess_Cm_floor*N0*hr then return 0 end
  local hp = math.max(h, 0)
  return ess_Cm/(hp^2 + epsilon^2)^0.5
end

function N(h, sigma, N0, hr, m)
  --epsilon = N0*hr/(-sigma)
  epsilon = 0.001
  if ess_N_hr_over_h == 1 then
    local hp = math.max(h, 0)
    return ess_Nnum(N0, hr, m)/(hp^2 + epsilon^2)^0.5
  end
  effectivePressure = N0*(hr - h)/(h^2 + epsilon^2)^0.5 + 0.01
  return effectivePressure
end

-- ESS: ess_mc (m/yr; set by ess/elmer.py from [elmer] sheet_melt_k / ESS_SHEET_MELT_K, default 0 = off): refreezing
-- seals the sheet, K = K(N) g(m), g = (1 - m-/mc)^2 for m- < mc and 0 beyond, m- = max(-m, 0) (melt m >= 0: g = 1).
-- The seal is complete (K = 0) wherever the bed refreezes faster than mc: a refreezing edge (m ~ b/sqrt(s), b < 0) is
-- sealed over s < (b/mc)^2 whatever K(N), cannot be supplied, empties and goes cold, so the only steady edges have
-- b >= 0. (A seal that only decays, 1/(1 + (m-/mc)^2), left K(N) large enough to feed the edge: job 32800.)
-- m is conductivity's and dkappadN's second argument (nil: g = 1).
ess_mc = ess_mc or 0
function ess_meltK(m)
  if ess_mc <= 0 or m == nil or m >= 0 then return 1 end
  local r = -m/ess_mc
  if r >= 1 then return 0 end
  return (1 - r)^2
end

function conductivity(EP, m)
  --return 0
  return (D0*(smoothplus(EP, 0.01))^(-k0) - D0*(smoothplus(N(0,0,N0,hr),0.01))^(-k0))*ess_meltK(m)
end

-- ESS: the derivative of conductivity(EP) = D0 sp(N)^(-k0) - const, sp(x) = log(1 + exp(10 x))/10, so
-- dK/dN = -k0 D0 sp(N)^(-(k0+1)) sigma(10 N), sigma(x) = 1/(1 + exp(-x)) (= sp'(N)). The Marine_Term form had N^(-(k0+1))
-- and 1/(1 + exp(10 N)) (= 1 - sigma: ~exp(-10 N), i.e. ~0 for N of 0.1 .. 100 MPa); only a Newton linearisation
-- uses it (SheetSolverhwCS "Sheet Newton"), Picard never did.
function dkappadN(EP, m)
  local sp = smoothplus(EP, 0.01)
  if sp == math.huge then return 0 end
  return -k0*D0*sp^(-(k0+1))/(1 + math.exp(-10*EP))*ess_meltK(m)
end

function dNdh(h, sigma, N0, hr, m)
  --epsilon = N0*hr/(-sigma)
  epsilon = 0.001
  if ess_N_hr_over_h == 1 then
    local hp = math.max(h, 0)
    return -ess_Nnum(N0, hr, m)*hp/(hp^2 + epsilon^2)^1.5
  end
  return -N0*(hr*h + epsilon^2)/(h^2 + epsilon^2)^1.5
end

-- the second derivative (used by a Newton linearisation only)
function d2Ndh2(h, N0, hr, m)
  epsilon = 0.001
  if ess_N_hr_over_h == 1 then
    if h <= 0 then return 0 end
    return ess_Nnum(N0, hr, m)*(2*h^2 - epsilon^2)/(h^2 + epsilon^2)^2.5
  end
  return 2*N0*(hr + eps)/((h + eps)^3)
end

function InitialSheet(x)
  return 1e-4 + 0*0.05*math.exp(-((x-3e6)/5e4)^2)
end

-- melt rate from the heat solver's nodal loads at the temperate bed (per area: / boundary weight); y < 1:
-- halved (the periodic master side: ElmerStreams' fix for the doubled master load). ESS passes y = W where
-- that halving is not wanted (as the non-periodic Marine_Term template does).
function getmeltrate(loads,weights,friction, gm, time,y,W)
  --y_spacing  = W/y_nodes

  if gm <= 0.0 then
    return 0.0
  else
    melt =  -(loads)/(weights*rhoi*Lw) --weights*
    melt = IfThenElse(time < 1e-4, 0, melt)
    if y < 1 then
      melt = melt/2
    end
    return melt
  end
end

-- ESS: hydrology overrides for a running job. If the work directory (two levels up from the run directory Elmer
-- runs in, e.g. work/coarse_rect_gl549_w130/) holds hydro_overrides.lua, it is run here, after the parameters above,
-- so it can set e.g. "D0 = 1e5", "gthf = 0.065 * yearinsec / MPainPa" (geothermal flux, W/m^2), or "Tsurf = 264.15" (loaded before the sections, so the sif's #Tsurf reads it). The functions read these globals at every call, so the new values hold from the first
-- step of every Elmer run started after the file appears (force one with remesh_now). Each run then writes the values
-- in force to hydro_overrides_applied in its run directory (the check). No file: nothing changes.
do
  local fn = "../../hydro_overrides.lua"
  local f = io and io.open(fn, "r")
  if f then
    f:close()
    local chunk, err = loadfile(fn)
    if chunk then
      chunk()
      local g = io.open("hydro_overrides_applied", "w")
      if g then
        g:write(string.format("D0 = %.6g\nk0 = %.6g\nN0 = %.6g\nhr = %.6g\nTsurf = %.6g\n", D0, k0, N0, hr, Tsurf or -1))
        g:write(string.format("gthf = %.6g (%.4g mW/m^2)\naDIM = %.6g\nfcoeff = %.6g\n", gthf or -1, (gthf or 0) * (MPainPa or 1e6) / (yearinsec or 1) * 1e3, aDIM or -1, fcoeff or -1))
        g:close()
      end
    else
      local g = io.open("hydro_overrides_error", "w")
      if g then g:write(tostring(err) .. "\n"); g:close() end
    end
  end
end
