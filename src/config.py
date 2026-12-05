import os

# =========================
# Paths
# =========================
INPUT_PATH = os.path.join("data", "SampleRoomScan.ply")
VALIDATION_INPUT_PATHS = [
    INPUT_PATH,
    os.path.join("data", "SampleRoomScan2.ply"),
]

OUTPUT_DIR = "outputs"
ENABLE_VISUALIZATION = True


# =========================
# Preprocessing
# =========================
OUTLIER_NB_NEIGHBORS = 20
OUTLIER_STD_RATIO = 2.0
VOXEL_SIZE = 0.03


# =========================
# Normals
# =========================
NORMAL_RADIUS = 0.15
NORMAL_MAX_NN = 50


# =========================
# Plane extraction
# =========================
PLANE_DISTANCE_THRESHOLD = 0.03
PLANE_RANSAC_N = 3
PLANE_NUM_ITERATIONS = 1200
MAX_PLANES = 12
MIN_PLANE_SIZE = 600


# =========================
# Residual clustering
# =========================
OBJECT_DBSCAN_EPS = 0.085
OBJECT_DBSCAN_MIN_POINTS = 18
MIN_OBJECT_CLUSTER_SIZE = 18


# =========================
# Plane semantics
# =========================
LOW_ZONE_RATIO = 0.20
HIGH_ZONE_RATIO = 0.20
THIN_STRUCT_RATIO = 0.12
TALL_STRUCT_RATIO = 0.45
HORIZONTAL_SCORE_THRESH = 0.75
VERTICAL_SCORE_THRESH = 0.35
LARGE_FOOTPRINT_RATIO = 0.12


# =========================
# Residual geometry feature bands
# =========================
NORMAL_HORIZONTAL_BAND = 0.75
NORMAL_VERTICAL_BAND = 0.25


# =========================
# Furniture geometry limits (RELAXED)
# =========================
FURNITURE_MIN_HEIGHT_RATIO = 0.01
FURNITURE_MAX_HEIGHT_RATIO = 0.90

FURNITURE_MIN_FOOTPRINT_RATIO = 0.0001
FURNITURE_MAX_FOOTPRINT_RATIO = 0.45

FURNITURE_MIN_WIDTH = 0.04
FURNITURE_MIN_DEPTH = 0.04
FURNITURE_MIN_HEIGHT = 0.03

FURNITURE_MAX_WIDTH = 4.00
FURNITURE_MAX_DEPTH = 4.00
FURNITURE_MAX_HEIGHT = 2.50


# =========================
# Floor / Ceiling proximity
# =========================
FURNITURE_FLOOR_DISTANCE_MAX = 0.50
FURNITURE_CEILING_CLEARANCE_MIN = 0.04


# =========================
# Wall handling (RELAXED)
# =========================
WALL_MIN_RELATIVE_SIZE = 0.45
WALL_NEAR_DISTANCE_MAX = 0.05
WALL_PROTRUSION_MIN = 0.04


# =========================
# Structural rejection (VERY STRICT → only obvious structure)
# =========================
STRUCT_TOO_TALL_RATIO = 0.98
STRUCT_TOO_LARGE_FOOTPRINT_RATIO = 0.75

STRUCT_WALL_THINNESS_MAX = 0.02
STRUCT_WALL_HEIGHT_RATIO_MIN = 0.70

STRUCT_NEAR_CEILING_DISTANCE_MAX = 0.02

STRUCT_VERTICAL_ONLY_FRACTION = 0.999
STRUCT_HORIZONTAL_SUPPORT_MIN = 0.005


# =========================
# Furniture scoring (RELAXED)
# =========================
CONFIDENT_FURNITURE_SCORE = 2
FALLBACK_FURNITURE_SCORE = 1
MIN_FALLBACK_POINTS = 15


# =========================
# Shape compactness (RELAXED)
# =========================
COMPACTNESS_MAX = 100000.0


# =========================
# Lightweight mini-plane probing
# =========================
MINI_PLANE_MIN_POINTS = 90
MINI_PLANE_MAX_FITS = 2
MINI_PLANE_DISTANCE_THRESHOLD = 0.025
MINI_PLANE_MIN_INLIER_RATIO = 0.12
