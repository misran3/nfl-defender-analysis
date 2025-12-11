from typing import Dict, Tuple, Optional

import numpy as np
import pandas as pd


def create_spatial_bins(
    df: pd.DataFrame,
    bin_size: float = 1.0,
    x_bounds: Tuple[float, float] = (-30, 30),
    y_bounds: Tuple[float, float] = (-30, 30),
    x_col: str = 'relative_x',
    y_col: str = 'relative_y'
) -> pd.DataFrame:
    """
    Create spatial bins for 2D histogram aggregation.

    Args:
        df: DataFrame with relative position columns
        bin_size: Size of bins in yards
        x_bounds: (min, max) bounds for x-axis
        y_bounds: (min, max) bounds for y-axis
        x_col: Column name for x positions
        y_col: Column name for y positions

    Returns:
        pd.DataFrame: DataFrame with added bin columns (x_bin, y_bin)
    """
    print("\nCreating spatial bins...")
    print(f"  Bin size: {bin_size} yards")
    print(f"  X bounds: {x_bounds}")
    print(f"  Y bounds: {y_bounds}")

    # Create bins
    x_bins = np.arange(x_bounds[0], x_bounds[1] + bin_size, bin_size)
    y_bins = np.arange(y_bounds[0], y_bounds[1] + bin_size, bin_size)

    # Assign observations to bins
    df['x_bin'] = pd.cut(df[x_col], bins=x_bins, labels=x_bins[:-1], include_lowest=True)
    df['y_bin'] = pd.cut(df[y_col], bins=y_bins, labels=y_bins[:-1], include_lowest=True)

    # Convert to numeric (bin centers)
    df['x_bin'] = pd.to_numeric(df['x_bin'])
    df['y_bin'] = pd.to_numeric(df['y_bin'])

    # Remove observations outside bounds
    initial_count = len(df)
    df = df.dropna(subset=['x_bin', 'y_bin'])
    removed_count = initial_count - len(df)

    print(f"✅ Binning complete:")
    print(f"  - Total bins: {len(x_bins)-1} x {len(y_bins)-1} = {(len(x_bins)-1) * (len(y_bins)-1)}")
    print(f"  - Observations in bounds: {len(df):,}")
    print(f"  - Observations removed (out of bounds): {removed_count:,}")

    return df


def aggregate_by_bins(
    df: pd.DataFrame,
    normalize: bool = True,
    group_col: Optional[str] = None
) -> pd.DataFrame:
    """
    Aggregate observations by spatial bins.

    Args:
        df: DataFrame with x_bin and y_bin columns
        normalize: Whether to normalize counts by total observations
        group_col: Optional column to group by (e.g., 'coverage_simplified')

    Returns:
        pd.DataFrame: Aggregated data with columns:
            - x_bin, y_bin: Bin centers
            - count: Number of observations
            - density: Normalized density (if normalize=True)
            - [group_col]: Group value (if group_col provided)
    """
    print(f"\nAggregating by bins...")
    if group_col:
        print(f"  Grouping by: {group_col}")

    # Group by bins (and optional group column)
    group_cols = ['x_bin', 'y_bin']
    if group_col:
        group_cols.append(group_col)

    # Count observations per bin
    agg_df = df.groupby(group_cols, observed=True).size().reset_index(name='count')

    # Normalize if requested
    if normalize:
        if group_col:
            # Normalize within each group
            agg_df['density'] = agg_df.groupby(group_col, observed=True)['count'].transform(
                lambda x: x / x.sum()
            )
        else:
            # Normalize overall
            agg_df['density'] = agg_df['count'] / agg_df['count'].sum()

        print(f"✅ Aggregation complete:")
        print(f"  - Total bins with data: {len(agg_df):,}")
        print(f"  - Count range: {agg_df['count'].min()} to {agg_df['count'].max()}")
        print(f"  - Density range: {agg_df['density'].min():.6f} to {agg_df['density'].max():.6f}")
    else:
        print(f"✅ Aggregation complete:")
        print(f"  - Total bins with data: {len(agg_df):,}")
        print(f"  - Count range: {agg_df['count'].min()} to {agg_df['count'].max()}")

    return agg_df


def aggregate_overall(
    df: pd.DataFrame,
    bin_size: float = 1.0,
    spatial_bounds: Tuple[float, float, float, float] = (-30, 30, -30, 30),
    normalize: bool = True
) -> pd.DataFrame:
    """
    Create overall aggregation (all plays combined).

    Args:
        df: Preprocessed DataFrame with relative positions
        bin_size: Size of spatial bins in yards
        spatial_bounds: (x_min, x_max, y_min, y_max)
        normalize: Whether to normalize density

    Returns:
        pd.DataFrame: Aggregated data for all plays
    """
    print("\n" + "="*80)
    print("AGGREGATION: Overall (All Plays)")
    print("="*80)

    x_bounds = (spatial_bounds[0], spatial_bounds[1])
    y_bounds = (spatial_bounds[2], spatial_bounds[3])

    # Create bins
    df_binned = create_spatial_bins(df, bin_size, x_bounds, y_bounds)

    # Aggregate
    agg_df = aggregate_by_bins(df_binned, normalize=normalize)

    print("="*80)
    return agg_df


def aggregate_by_coverage(
    df: pd.DataFrame,
    bin_size: float = 1.0,
    spatial_bounds: Tuple[float, float, float, float] = (-30, 30, -30, 30),
    normalize: bool = True,
    coverage_col: str = 'coverage_simplified'
) -> Dict[str, pd.DataFrame]:
    """
    Create separate aggregations for each coverage type.

    Args:
        df: Preprocessed DataFrame with relative positions
        bin_size: Size of spatial bins in yards
        spatial_bounds: (x_min, x_max, y_min, y_max)
        normalize: Whether to normalize density
        coverage_col: Column name for coverage type

    Returns:
        Dict[str, pd.DataFrame]: Dictionary mapping coverage type to aggregated data
    """
    print("\n" + "="*80)
    print("AGGREGATION: By Coverage Type")
    print("="*80)

    x_bounds = (spatial_bounds[0], spatial_bounds[1])
    y_bounds = (spatial_bounds[2], spatial_bounds[3])

    # Create bins
    df_binned = create_spatial_bins(df, bin_size, x_bounds, y_bounds)

    # Aggregate with grouping
    agg_df = aggregate_by_bins(df_binned, normalize=normalize, group_col=coverage_col)

    # Split into separate DataFrames by coverage type
    coverage_types = agg_df[coverage_col].unique()
    result = {}

    for coverage in coverage_types:
        result[coverage] = agg_df[agg_df[coverage_col] == coverage].copy()
        print(f"\n  {coverage}: {len(result[coverage]):,} bins")

    print("="*80)
    return result


def aggregate_by_outcome(
    df: pd.DataFrame,
    bin_size: float = 1.0,
    spatial_bounds: Tuple[float, float, float, float] = (-30, 30, -30, 30),
    normalize: bool = True,
    outcome_col: str = 'pass_outcome'
) -> Dict[str, pd.DataFrame]:
    """
    Create separate aggregations for each pass outcome.

    Args:
        df: Preprocessed DataFrame with relative positions
        bin_size: Size of spatial bins in yards
        spatial_bounds: (x_min, x_max, y_min, y_max)
        normalize: Whether to normalize density
        outcome_col: Column name for pass outcome

    Returns:
        Dict[str, pd.DataFrame]: Dictionary mapping outcome to aggregated data
    """
    print("\n" + "="*80)
    print("AGGREGATION: By Pass Outcome")
    print("="*80)

    x_bounds = (spatial_bounds[0], spatial_bounds[1])
    y_bounds = (spatial_bounds[2], spatial_bounds[3])

    # Create bins
    df_binned = create_spatial_bins(df, bin_size, x_bounds, y_bounds)

    # Aggregate with grouping
    agg_df = aggregate_by_bins(df_binned, normalize=normalize, group_col=outcome_col)

    # Split into separate DataFrames by outcome
    outcomes = agg_df[outcome_col].unique()
    result = {}

    for outcome in outcomes:
        result[outcome] = agg_df[agg_df[outcome_col] == outcome].copy()
        print(f"\n  {outcome}: {len(result[outcome]):,} bins")

    print("="*80)
    return result


def aggregate_by_distance(
    df: pd.DataFrame,
    bin_size: float = 1.0,
    spatial_bounds: Tuple[float, float, float, float] = (-30, 30, -30, 30),
    normalize: bool = True,
    distance_col: str = 'pass_distance_category'
) -> Dict[str, pd.DataFrame]:
    """
    Create separate aggregations for each pass distance category.

    Args:
        df: Preprocessed DataFrame with relative positions
        bin_size: Size of spatial bins in yards
        spatial_bounds: (x_min, x_max, y_min, y_max)
        normalize: Whether to normalize density
        distance_col: Column name for pass distance category

    Returns:
        Dict[str, pd.DataFrame]: Dictionary mapping distance category to aggregated data
    """
    print("\n" + "="*80)
    print("AGGREGATION: By Pass Distance")
    print("="*80)

    x_bounds = (spatial_bounds[0], spatial_bounds[1])
    y_bounds = (spatial_bounds[2], spatial_bounds[3])

    # Create bins
    df_binned = create_spatial_bins(df, bin_size, x_bounds, y_bounds)

    # Aggregate with grouping
    agg_df = aggregate_by_bins(df_binned, normalize=normalize, group_col=distance_col)

    # Split into separate DataFrames by distance category
    distances = agg_df[distance_col].unique()
    result = {}

    for distance in distances:
        result[distance] = agg_df[agg_df[distance_col] == distance].copy()
        print(f"\n  {distance}: {len(result[distance]):,} bins")

    print("="*80)
    return result


def aggregate_all(
    df: pd.DataFrame,
    bin_size: float = 1.0,
    spatial_bounds: Tuple[float, float, float, float] = (-30, 30, -30, 30),
    normalize: bool = True,
    groups: Dict[str, bool] = None
) -> Dict[str, any]:
    """
    Create all aggregations specified in groups configuration.

    Args:
        df: Preprocessed DataFrame with relative positions
        bin_size: Size of spatial bins in yards
        spatial_bounds: (x_min, x_max, y_min, y_max)
        normalize: Whether to normalize density
        groups: Dictionary specifying which aggregations to create

    Returns:
        Dict: Dictionary containing all requested aggregations
    """
    if groups is None:
        groups = {
            'overall': True,
            'by_coverage': True,
            'by_outcome': True,
            'by_distance': True
        }

    print("\n" + "="*80)
    print("CREATING ALL AGGREGATIONS (STEP 1.4)")
    print("="*80)
    print(f"Input data: {len(df):,} observations")
    print(f"Bin size: {bin_size} yards")
    print(f"Spatial bounds: {spatial_bounds}")
    print(f"Normalize density: {normalize}")
    print(f"\nGroups to create:")
    for group, enabled in groups.items():
        print(f"  - {group}: {enabled}")
    print("="*80)

    result = {}

    # Overall aggregation
    if groups.get('overall', False):
        result['overall'] = aggregate_overall(df, bin_size, spatial_bounds, normalize)

    # By coverage type
    if groups.get('by_coverage', False):
        result['by_coverage'] = aggregate_by_coverage(df, bin_size, spatial_bounds, normalize)

    # By pass outcome
    if groups.get('by_outcome', False):
        result['by_outcome'] = aggregate_by_outcome(df, bin_size, spatial_bounds, normalize)

    # By pass distance
    if groups.get('by_distance', False):
        result['by_distance'] = aggregate_by_distance(df, bin_size, spatial_bounds, normalize)

    print("\n" + "="*80)
    print("ALL AGGREGATIONS COMPLETE")
    print("="*80)
    print(f"Created {len(result)} aggregation groups")

    return result


def save_aggregations(
    aggregations: Dict[str, any],
    output_prefix: str = "aggregated"
) -> None:
    """
    Save aggregated data to Parquet files.

    Args:
        aggregations: Dictionary of aggregations from aggregate_all()
        output_prefix: Prefix for output filenames
    """
    from .utils import save_to_parquet

    print("\n" + "="*80)
    print("SAVING AGGREGATIONS")
    print("="*80)

    for group_name, data in aggregations.items():
        if isinstance(data, pd.DataFrame):
            # Single DataFrame (e.g., 'overall')
            filename = f"{output_prefix}_{group_name}"
            save_to_parquet(data, filename, subdir='aggregated')
        elif isinstance(data, dict):
            # Dictionary of DataFrames (e.g., 'by_coverage')
            for subgroup_name, subgroup_data in data.items():
                filename = f"{output_prefix}_{group_name}_{subgroup_name}"
                save_to_parquet(subgroup_data, filename, subdir='aggregated')

    print("="*80)
