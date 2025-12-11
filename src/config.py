# =============================================================================
# DIRECTORIES
# =============================================================================

DATA_DIR = "data"
TRAIN_DIR = "data/train"

# =============================================================================
# DATA SELECTION PARAMETERS
# =============================================================================


# Weeks to process (list of integers 1-18, or None for all weeks)
# Examples:
#   WEEKS = [1]              # Week 1 only
#   WEEKS = [1, 2, 3, 4]     # Weeks 1-4
#   WEEKS = None             # All 18 weeks
WEEKS = [1]

# =============================================================================
# PREPROCESSING PARAMETERS
# =============================================================================

# Whether to use cached data
USE_CACHE = True

# Whether to filter for defensive coverage players only
FILTER_DEFENSE = True

# Whether to remove sack plays (no airborne ball)
REMOVE_SACKS = True

# Whether to add categorical features
ADD_CATEGORIES = True

# Whether to save preprocessed data
SAVE_PREPROCESSED = True

# =============================================================================
# AGGREGATION PARAMETERS 
# =============================================================================

# Bin size for 2D histogram (in yards)
BIN_SIZE = 1.0  # 1-yard bins

# Spatial bounds for aggregation (relative to ball landing location)
# Format: (x_min, x_max, y_min, y_max)
SPATIAL_BOUNDS = (-30, 30, -30, 30)  # 60x60 yard area centered on ball

# Whether to normalize density by total observations
NORMALIZE_DENSITY = True

# Aggregation groups to create
AGGREGATION_GROUPS = {
    'overall': True,              # All plays combined
    'by_coverage': True,          # Separate by Man/Zone
    'by_outcome': True,           # Separate by Complete/Incomplete/Intercepted
    'by_distance': True,          # Separate by Short/Medium/Deep
}

# =============================================================================
# VISUALIZATION PARAMETERS
# =============================================================================

# DPI for saved figures
FIGURE_DPI = 300

# Colormap for heatmaps
COLORMAP = 'YlOrRd'  # Yellow-Orange-Red

# =============================================================================
# OUTPUT PARAMETERS
# =============================================================================

# Directory for outputs (relative to project root)
OUTPUT_DIR = 'outputs'

# Directory for cache (relative to project root)
CACHE_DIR = 'cache'

# Whether to save figures
SAVE_FIGURES = True

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_week_label():
    """Get a human-readable label for the selected weeks."""
    if WEEKS is None:
        return "All_Weeks"
    elif len(WEEKS) == 1:
        return f"Week_{WEEKS[0]}"
    else:
        return f"Weeks_{WEEKS[0]}_to_{WEEKS[-1]}"


def get_preprocessed_filename():
    """Get the filename for preprocessed data based on WEEKS parameter."""
    if WEEKS is None:
        return "preprocessed_all_weeks"
    elif len(WEEKS) == 1:
        return f"preprocessed_week_{WEEKS[0]}"
    else:
        week_str = '_'.join(map(str, WEEKS))
        return f"preprocessed_weeks_{week_str}"


def print_config():
    """Print current configuration settings."""
    print("="*80)
    print("ANALYSIS CONFIGURATION")
    print("="*80)
    print("\nDirectories:")
    print(f"  Data directory: {DATA_DIR}")
    print(f"  Output directory: {OUTPUT_DIR}")
    print(f"  Cache directory: {CACHE_DIR}")
    print("\nData Selection:")
    print(f"  Weeks: {WEEKS if WEEKS else 'All (1-18)'}")
    print("\nPreprocessing:")
    print(f"  Use cache: {USE_CACHE}")
    print(f"  Filter defense: {FILTER_DEFENSE}")
    print(f"  Remove sacks: {REMOVE_SACKS}")
    print(f"  Add categories: {ADD_CATEGORIES}")
    print(f"  Save preprocessed: {SAVE_PREPROCESSED}")
    print("\nAggregation:")
    print(f"  Bin size: {BIN_SIZE} yards")
    print(f"  Spatial bounds: {SPATIAL_BOUNDS}")
    print(f"  Normalize density: {NORMALIZE_DENSITY}")
    print("  Groups enabled:")
    for group, enabled in AGGREGATION_GROUPS.items():
        print(f"    - {group}: {enabled}")
    print("\nOutput:")
    print(f"  Save figures: {SAVE_FIGURES}")
    print(f"  Figure DPI: {FIGURE_DPI}")
    print("="*80)


if __name__ == "__main__":
    print_config()
