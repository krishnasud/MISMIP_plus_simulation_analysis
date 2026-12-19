
yearinsec = 365.25*24.0*60.0*60.0
rhoi = 910.0/(1.0e6*yearinsec^2)
rhow = 1027.0/(1.0e6*yearinsec^2)

gravity = -9.81*yearinsec^2

GLTolerance = 1.0e-4

mm = 1.0/3.0
nn = 3.0

MINH = 10.0

beta = 0.1/1000.0

eta = 0.118
--!(1.0*100.0)^(-1.0/nn)
--! approx minus 5C

zsl = 0.0

-- MISMIP+ bedrock elevation, Eq. (1) and Table 1 of Cornford et al. (2020)
xbar = 300.0e3
B0   = -150.0
B2   = -728.8
B4   = 343.91
B6   = -50.75
wc   = 24.0e3
fc   = 4.0e3
dc   = 500.0

-- where gl = 1, 

function mismip_bedrock(x, y)
  local Bx = B0 + B2*(x/xbar)^2 + B4*(x/xbar)^4 + B6*(x/xbar)^6
  local By = dc*( 1.0/(1.0 + math.exp(-2.0*(y - wc)/fc))
                + 1.0/(1.0 + math.exp( 2.0*(y + wc)/fc)) )
  return math.max(Bx + By, -720.0)
end

function ice_draft(x, y, H)
  local base_afloat = -(rhoi/rhow) * H
  return math.max(mismip_bedrock(x, y), base_afloat)
end

function Zs(x, y, H)
  return ice_draft(x, y, H) + H
end

function ice2_melt(zd, zb) --paper zb is scrip bedrock and paper zd is script zb
  local cavity = zd - zb 
  local m1 = 0.2 * math.tanh(cavity/75.0) * math.max(-100.0 - zd, 0.0)
  return -m1   -- sif convention: negative = ablation (see Body Force 1 comment)
end