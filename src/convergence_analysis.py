from typing import Tuple

import numpy as np
import pandas as pd
from scipy import stats


def create_time_bins(
    df: pd.DataFrame,
    time_col: str = 'time_since_throw',
    bin_size: float = 0.1,
    max_time: float = 3.0
) -> pd.DataFrame:
    """
    Create time bins for temporal aggregation.

    Args:
        df: DataFrame with time_since_throw column
        time_col: Name of time column
        bin_size: Size of time bins in seconds (default: 0.1s)
        max_time: Maximum time to include (default: 3.0s)

    Returns:
        pd.DataFrame: Input DataFrame with added 'time_bin' column
    """
    print(f"\nCreating time bins...")
    print(f"  Bin size: {bin_size}s")
    print(f"  Max time: {max_time}s")

    # Filter for valid time range
    df_filtered = df[(df[time_col] > 0) & (df[time_col] <= max_time)].copy()

    # Create bins: round to nearest bin_size
    df_filtered['time_bin'] = (df_filtered[time_col] / bin_size).round() * bin_size

    initial_count = len(df)
    filtered_count = len(df_filtered)
    removed_count = initial_count - filtered_count

    print(f"✓ Time binning complete:")
    print(f"  - Observations in range: {filtered_count:,}")
    print(f"  - Observations removed: {removed_count:,}")
    print(f"  - Unique time bins: {df_filtered['time_bin'].nunique()}")

    return df_filtered


def aggregate_by_coverage(
    df: pd.DataFrame,
    time_col: str = 'time_bin',
    distance_col: str = 'distance_to_ball',
    coverage_col: str = 'coverage_simplified'
) -> pd.DataFrame:
    """
    Aggregate defensive distance by coverage type over time.

    Args:
        df: DataFrame with time bins and coverage info
        time_col: Name of time bin column
        distance_col: Name of distance column
        coverage_col: Name of coverage type column

    Returns:
        pd.DataFrame: Aggregated data with columns:
            - time_bin: Time bin (seconds)
            - coverage: Coverage type (Man/Zone)
            - mean_distance: Mean distance to ball (yards)
            - sem: Standard error of mean
            - count: Number of observations
            - ci_lower: Lower 95% confidence interval
            - ci_upper: Upper 95% confidence interval
    """
    print(f"\n{'='*80}")
    print("AGGREGATING BY COVERAGE TYPE")
    print(f"{'='*80}")

    # Group by time bin and coverage type
    grouped = df.groupby([time_col, coverage_col], observed=True)[distance_col]

    # Calculate statistics
    agg_df = grouped.agg([
        ('mean_distance', 'mean'),
        ('std', 'std'),
        ('count', 'count')
    ]).reset_index()

    # Calculate standard error of mean
    agg_df['sem'] = agg_df['std'] / np.sqrt(agg_df['count'])

    # Calculate 95% confidence intervals
    confidence = 0.95
    agg_df['ci_lower'] = agg_df.apply(
        lambda row: row['mean_distance'] - stats.t.ppf((1 + confidence) / 2, row['count'] - 1) * row['sem']
        if row['count'] > 1 else row['mean_distance'],
        axis=1
    )
    agg_df['ci_upper'] = agg_df.apply(
        lambda row: row['mean_distance'] + stats.t.ppf((1 + confidence) / 2, row['count'] - 1) * row['sem']
        if row['count'] > 1 else row['mean_distance'],
        axis=1
    )

    # Rename column for clarity
    agg_df.rename(columns={coverage_col: 'coverage'}, inplace=True)

    print(f"\n✓ Aggregation complete:")
    print(f"  - Total time bins: {agg_df[time_col].nunique()}")
    print(f"  - Coverage types: {agg_df['coverage'].unique().tolist()}")
    print(f"\nSample sizes by coverage:")
    for coverage in agg_df['coverage'].unique():
        coverage_data = agg_df[agg_df['coverage'] == coverage]
        total_obs = coverage_data['count'].sum()
        print(f"  - {coverage}: {total_obs:,} observations across {len(coverage_data)} time bins")

    print(f"{'='*80}")

    return agg_df[['time_bin', 'coverage', 'mean_distance', 'sem', 'count', 'ci_lower', 'ci_upper']]


def aggregate_by_outcome(
    df: pd.DataFrame,
    time_col: str = 'time_bin',
    distance_col: str = 'distance_to_ball',
    outcome_col: str = 'pass_outcome'
) -> pd.DataFrame:
    """
    Aggregate defensive distance by pass outcome over time.

    Args:
        df: DataFrame with time bins and pass outcome info
        time_col: Name of time bin column
        distance_col: Name of distance column
        outcome_col: Name of pass outcome column

    Returns:
        pd.DataFrame: Aggregated data with columns:
            - time_bin: Time bin (seconds)
            - outcome: Pass outcome (Complete/Incomplete/Intercepted)
            - mean_distance: Mean distance to ball (yards)
            - sem: Standard error of mean
            - count: Number of observations
            - ci_lower: Lower 95% confidence interval
            - ci_upper: Upper 95% confidence interval
    """
    print(f"\n{'='*80}")
    print("AGGREGATING BY PASS OUTCOME")
    print(f"{'='*80}")

    # Group by time bin and outcome
    grouped = df.groupby([time_col, outcome_col], observed=True)[distance_col]

    # Calculate statistics
    agg_df = grouped.agg([
        ('mean_distance', 'mean'),
        ('std', 'std'),
        ('count', 'count')
    ]).reset_index()

    # Calculate standard error of mean
    agg_df['sem'] = agg_df['std'] / np.sqrt(agg_df['count'])

    # Calculate 95% confidence intervals
    confidence = 0.95
    agg_df['ci_lower'] = agg_df.apply(
        lambda row: row['mean_distance'] - stats.t.ppf((1 + confidence) / 2, row['count'] - 1) * row['sem']
        if row['count'] > 1 else row['mean_distance'],
        axis=1
    )
    agg_df['ci_upper'] = agg_df.apply(
        lambda row: row['mean_distance'] + stats.t.ppf((1 + confidence) / 2, row['count'] - 1) * row['sem']
        if row['count'] > 1 else row['mean_distance'],
        axis=1
    )

    # Rename column for clarity
    agg_df.rename(columns={outcome_col: 'outcome'}, inplace=True)

    print(f"\n✓ Aggregation complete:")
    print(f"  - Total time bins: {agg_df[time_col].nunique()}")
    print(f"  - Pass outcomes: {agg_df['outcome'].unique().tolist()}")
    print(f"\nSample sizes by outcome:")
    for outcome in agg_df['outcome'].unique():
        outcome_data = agg_df[agg_df['outcome'] == outcome]
        total_obs = outcome_data['count'].sum()
        print(f"  - {outcome}: {total_obs:,} observations across {len(outcome_data)} time bins")

    print(f"{'='*80}")

    return agg_df[['time_bin', 'outcome', 'mean_distance', 'sem', 'count', 'ci_lower', 'ci_upper']]


def prepare_convergence_data(
    df: pd.DataFrame,
    bin_size: float = 0.1,
    max_time: float = 3.0
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prepare all aggregated data for convergence visualization.

    This is a convenience function that runs all aggregation steps.

    Args:
        df: Preprocessed DataFrame with tracking data
        bin_size: Time bin size in seconds (default: 0.1s)
        max_time: Maximum time to analyze (default: 3.0s)

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]:
            - df_by_coverage: Aggregated data by coverage type
            - df_by_outcome: Aggregated data by pass outcome
    """
    print("\n" + "="*80)
    print("PREPARING CONVERGENCE DATA FOR VISUALIZATION")
    print("="*80)

    print(f"\nInput data: {len(df):,} observations")

    # Step 1: Create time bins
    df_binned = create_time_bins(df, bin_size=bin_size, max_time=max_time)

    # Step 2: Aggregate by coverage
    df_by_coverage = aggregate_by_coverage(df_binned)

    # Step 3: Aggregate by outcome
    df_by_outcome = aggregate_by_outcome(df_binned)

    print("\n" + "="*80)
    print("DATA PREPARATION COMPLETE")
    print("="*80)
    print(f"\nOutput DataFrames:")
    print(f"  - By coverage: {len(df_by_coverage)} rows")
    print(f"  - By outcome: {len(df_by_outcome)} rows")

    return df_by_coverage, df_by_outcome


def calculate_convergence_metrics(
    df: pd.DataFrame,
    group_col: str,
    time_col: str = 'time_bin',
    distance_col: str = 'mean_distance'
) -> pd.DataFrame:
    """
    Calculate convergence metrics for each group (coverage type or outcome).

    Metrics include:
    - Convergence rate (slope of distance over time)
    - Initial distance (at time=0)
    - Final distance (at max time)
    - Time to reach 5 yards

    Args:
        df: Aggregated DataFrame
        group_col: Column to group by ('coverage' or 'outcome')
        time_col: Time column name
        distance_col: Distance column name

    Returns:
        pd.DataFrame: Metrics for each group
    """
    print(f"\n{'='*80}")
    print(f"CALCULATING CONVERGENCE METRICS")
    print(f"{'='*80}")

    metrics = []

    for group in df[group_col].unique():
        group_data = df[df[group_col] == group].sort_values(time_col)

        # Linear regression for convergence rate
        x = group_data[time_col].values
        y = group_data[distance_col].values
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

        # Initial and final distances
        initial_distance = group_data[distance_col].iloc[0]
        final_distance = group_data[distance_col].iloc[-1]

        # Time to reach 5 yards (if applicable)
        within_5_yards = group_data[group_data[distance_col] <= 5]
        time_to_5_yards = within_5_yards[time_col].iloc[0] if len(within_5_yards) > 0 else None

        metrics.append({
            group_col: group,
            'convergence_rate': slope,
            'initial_distance': initial_distance,
            'final_distance': final_distance,
            'distance_change': final_distance - initial_distance,
            'time_to_5_yards': time_to_5_yards,
            'r_squared': r_value ** 2,
            'p_value': p_value
        })

    metrics_df = pd.DataFrame(metrics)

    print(f"\n✓ Metrics calculated:")
    print(metrics_df.to_string(index=False))
    print(f"{'='*80}")

    return metrics_df
