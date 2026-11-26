"""Compile-time constants for the multi-agent survival ecosystem."""
import math

# ---------------------------------------------------------------- world
WSIZE = 64.0
G = 128
CELL = WSIZE / (G - 1)
OBSTACLE_FRAC = 0.06

# ---------------------------------------------------------------- shared food
N_FOOD = 160
K_TYPES = 4
REGROW = 60
FLIP_PERIOD = 1200

# ---------------------------------------------------------------- agents
N_MAX = 64
AGENT_R = 0.5
EAT_R = 1.2
VMAX = 0.7
TURN_MAX = 0.35
FOV = 2.4
VIS = 14.0

# ---------------------------------------------------------------- physiology
E0 = 0.6
HP0 = 1.0
METAB = 0.0012
MOVE_COST = 0.0010
E_FOOD = 0.14
TOX_DMG = 0.14
TOX_E = 0.04
STARVE_DMG = 0.012
REGEN = 0.0008
REGEN_E = 0.35

# ---------------------------------------------------------------- endogenous selection
MIN_AGE = 250
MAX_AGE = 1500
REPRO_TH = 0.85
REPRO_HP = 0.50
REPRO_COST = 0.45
E_CHILD = 0.45
REPRO_CD = 150

# ---------------------------------------------------------------- strategies (oracle gate)
STRAT_ORACLE = 0
STRAT_BLIND = 1
STRAT_FIXED = 2
N_STRATS = 3

# ---------------------------------------------------------------- stats
NORD = 5          # meal-order bins: 1-3, 4-6, 7-10, 11-15, 16+
TWO_PI = 2.0 * math.pi
