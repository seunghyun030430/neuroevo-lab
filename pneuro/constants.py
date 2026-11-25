"""Shared constants for the ecosystem simulator and the neural cores.

Everything here is a module-level constant so Numba freezes it at compile time.
Units: world is a WSIZE x WSIZE square; one simulation step = one "tick".
Temperatures are normalised so the body's comfort set-point is 0.
"""
import math

# ---------------------------------------------------------------- world grid
WSIZE = 64.0            # world side length (world units)
G = 128                 # resolution of static fields (height, friction, SDF, temperature)
CELL = WSIZE / (G - 1)  # world units per grid cell
HSCALE = 6.0            # height field amplitude (world units) at roughness 1.0
NF_MAX = 192            # max food items per world
N_FOOD_LO = 130         # food items per training world (uniform range)
N_FOOD_HI = 180
K_TYPES = 4             # number of food types (colour + shape)

# ---------------------------------------------------------------- sensing
N_RAYS = 9
FOV = 2.4               # radians (~137 degrees)
VIS = 14.0              # vision range
RAY_CH = 6              # per ray: wall prox, food prox, R, G, B, shape
N_LOCAL = 3             # ambient temp, lateral temp gradient, slope ahead
N_TASTE = 4             # R, G, B, shape of the item eaten on the previous tick (0 otherwise)
N_INT = 5               # energy, hp, body temp, dHP, dEnergy
DE = N_RAYS * RAY_CH + N_LOCAL + N_TASTE   # external (basal) input size = 61
DI = N_INT                        # internal (apical) input size = 5
D_IN = DE + DI

# ---------------------------------------------------------------- body/physics
VMAX = 0.7
TURN_MAX = 0.35
AGENT_R = 0.5
EAT_R = 1.1
N_OUT = 3               # thrust, turn, eat (food in reach is consumed only while eat > 0)
FRIC_K = 0.7            # speed *= (1 - FRIC_K * friction)
SLOPE_K = 1.5           # speed /= (1 + SLOPE_K * uphill grade)

E0 = 0.6                # initial energy
METAB = 0.0016          # base metabolism per tick
MOVE_COST = 0.0015      # * thrust^2
UPHILL_COST = 0.004     # * height gained
COLD_COST = 0.002       # * cold excess
E_FOOD = 0.06           # energy per unit of positive food value
TOX_DMG = 0.08          # HP lost per unit of negative food value
TOX_E = 0.02            # energy lost per unit of negative food value (nausea)
STARVE_DMG = 0.01       # HP lost per tick at zero energy
TEMP_DMG = 0.02         # HP lost per tick per unit of temperature excess
REGEN = 0.001           # HP regained per tick when fed and comfortable

TB_RATE = 0.03          # body-temperature relaxation rate
TB_BAND = 0.35          # comfort band half-width around 0
ACT_HEAT = 0.4          # activity heat at full thrust
ICE_RAMP = 60.0         # ticks for an ice-age drop to fully apply

TWO_PI = 2.0 * math.pi

# ---------------------------------------------------------------- per-world scalar params (wp[])
W_NFOOD = 0
W_REGROW = 1
W_TOFF = 2
W_SAMP = 3
W_SPER = 4
W_SPH = 5
W_REGIME = 6
W_FLIP0 = 7
W_FLIPP = 8
W_ICET = 9
W_ICEMAG = 10
W_SX = 11
W_SY = 12
W_SH = 13
W_METAB = 14
W_TOXM = 15
NWP = 16

# ---------------------------------------------------------------- episode statistics (stats[])
NW = 5                  # time bins over the episode
NSINCE = 6              # bins of time since last regime change
SINCE_W = 25            # width of those bins (ticks)
S_ALIVE = 0
S_GAIN = 1
S_NUT = 2
S_TOX = 3
S_E = 4
S_HP = 5
S_DMG_TOX = 6
S_DMG_TEMP = 7
S_DMG_STARVE = 8
S_DIST = 9
S_TBIN = 10                       # toxic eats per episode bin   [NW]
S_NBIN = S_TBIN + NW              # nutritious eats per bin      [NW]
S_TSINCE = S_NBIN + NW            # toxic eats by time-since-change [NSINCE]
S_NSINCE = S_TSINCE + NSINCE      # nutritious eats by time-since-change [NSINCE]
NORD = 5                # bins of meal order: meals 1-3, 4-6, 7-10, 11-15, 16+
S_TORD = S_NSINCE + NSINCE        # toxic eats by meal order   [NORD]
S_NORD = S_TORD + NORD            # nutritious eats by meal order [NORD]
NSTAT = S_NORD + NORD

TRACE_CH = 10           # x, y, heading, energy, hp, body temp, ambient temp, thrust, regime, eat intent

# ---------------------------------------------------------------- architectures
ARCH_MLP = 0
ARCH_GRU = 1
ARCH_PYR = 2
ARCH_PYR_HEBB = 3
ARCH_PYR_ADD = 4
ARCH_MLP_HEBB = 5

COINC_TH = 0.25         # soma*apical coincidence threshold that opens plasticity
ELIG_DECAY = 0.9        # eligibility-trace decay

# ---------------------------------------------------------------- neural trace (viewer)
# Per tick NNEU_MAX floats; layout depends on architecture:
#   mlp  : h1[H], h2[H]
#   mlp_hebb : h1[H], h2[H], mean|hebb| of each hidden-1 unit's plastic synapses [H]
#   gru  : h[H], z[H] (update gate)
#   pyr* : branch[N*B], soma[N], apical[N], y[N], burst[N], |hebb|[N*B]
NNEU_MAX = 256
