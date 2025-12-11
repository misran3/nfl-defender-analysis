from typing import Optional

import numpy as np
import pandas as pd


def merge_input_output(
    df_input: pd.DataFrame,
    df_output: pd.DataFrame,
    df_supp: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    Merge input, output, and supplementary data into a single DataFrame.

    This function combines:
    - Input data (before pass thrown): player metadata, ball landing location
    - Output data (after pass thrown): player positions during ball flight
    - Supplementary data (optional): pass result, coverage type, etc.

    Args:
        df_input: Input tracking data (before pass)
        df_output: Output tracking data (after pass)
        df_supp: Supplementary play-level data (optional)

    Returns:
        pd.DataFrame: Merged dataset with combined information
    """
    print("\n" + "="*80)
    print("MERGING DATASETS")
    print("="*80)

    # Step 1: Select key columns from input data
    # We need: player identifiers, ball landing location, player metadata
    input_cols = [
        'game_id', 'play_id', 'nfl_id',
        'ball_land_x', 'ball_land_y',
        'player_name', 'player_position', 'player_side', 'player_role',
        'play_direction', 'absolute_yardline_number',
        # Motion metrics
        's', 'a', 'dir', 'o',
        # Physical attributes
        'player_height', 'player_weight', 'player_birth_date',
        # Competition flag
        'player_to_predict'
    ]

    # Check which columns exist in input
    available_input_cols = [col for col in input_cols if col in df_input.columns]
    df_input_subset = df_input[available_input_cols].drop_duplicates(
        subset=['game_id', 'play_id', 'nfl_id']
    )

    print(f"Input subset: {len(df_input_subset):,} unique player-play combinations")

    # Step 2: Merge input with output
    # Output has frame-by-frame positions (x, y) for each player after pass
    df_merged = df_output.merge(
        df_input_subset,
        on=['game_id', 'play_id', 'nfl_id'],
        how='inner'
    )

    print(f"After input-output merge: {len(df_merged):,} rows")

    # Step 3: Merge with supplementary data if provided
    if df_supp is not None:
        supp_cols = [
            'game_id', 'play_id', 'pass_result',
            'team_coverage_man_zone', 'team_coverage_type',
            'offense_formation'
        ]

        # Check which columns exist in supplementary
        available_supp_cols = [col for col in supp_cols if col in df_supp.columns]
        df_supp_subset = df_supp[available_supp_cols].drop_duplicates(
            subset=['game_id', 'play_id']
        )

        df_merged = df_merged.merge(
            df_supp_subset,
            on=['game_id', 'play_id'],
            how='left'
        )

        print(f"After supplementary merge: {len(df_merged):,} rows")

    print("="*80)

    return df_merged


def calculate_relative_positions(
    df: pd.DataFrame,
    player_x_col: str = 'x',
    player_y_col: str = 'y',
    ball_x_col: str = 'ball_land_x',
    ball_y_col: str = 'ball_land_y'
) -> pd.DataFrame:
    """
    Calculate player positions relative to ball landing location.

    Normalizes all plays so that the ball landing location becomes the origin (0, 0).
    This allows us to compare defensive positioning across different plays.

    Args:
        df: DataFrame with player positions and ball landing coordinates
        player_x_col: Column name for player x coordinate
        player_y_col: Column name for player y coordinate
        ball_x_col: Column name for ball landing x coordinate
        ball_y_col: Column name for ball landing y coordinate

    Returns:
        pd.DataFrame: Input DataFrame with added columns:
            - relative_x: Player x position relative to ball
            - relative_y: Player y position relative to ball
            - distance_to_ball: Euclidean distance from player to ball
    """
    print("\nCalculating relative positions...")

    # Calculate relative positions
    df['relative_x'] = df[player_x_col] - df[ball_x_col]
    df['relative_y'] = df[player_y_col] - df[ball_y_col]

    # Calculate Euclidean distance
    df['distance_to_ball'] = np.sqrt(
        df['relative_x']**2 + df['relative_y']**2
    )

    print(f"✅ Calculated relative positions for {len(df):,} player-frame observations")
    print(f"  - Distance to ball range: {df['distance_to_ball'].min():.2f} to {df['distance_to_ball'].max():.2f} yards")
    print(f"  - Mean distance to ball: {df['distance_to_ball'].mean():.2f} yards")

    return df


def filter_defensive_players(
    df: pd.DataFrame,
    player_side_col: str = 'player_side',
    player_role_col: str = 'player_role'
) -> pd.DataFrame:
    """
    Filter dataset to include only defensive coverage players.

    According to the implementation plan (Step 1.2), we focus on:
    - player_side == 'Defense'
    - player_role == 'Defensive Coverage'

    Args:
        df: Input DataFrame
        player_side_col: Column name for player side
        player_role_col: Column name for player role

    Returns:
        pd.DataFrame: Filtered DataFrame with defensive coverage players only
    """
    print("\nFiltering defensive coverage players...")

    initial_count = len(df)

    # Apply filters
    mask_defense = df[player_side_col] == 'Defense'
    mask_coverage = df[player_role_col] == 'Defensive Coverage'

    df_filtered = df[mask_defense & mask_coverage].copy()

    filtered_count = len(df_filtered)
    filtered_pct = (filtered_count / initial_count) * 100 if initial_count > 0 else 0

    print(f"✅ Filtered {initial_count:,} rows → {filtered_count:,} rows ({filtered_pct:.1f}%)")
    print(f"  - Removed {initial_count - filtered_count:,} non-defensive-coverage observations")

    return df_filtered


def remove_invalid_plays(
    df: pd.DataFrame,
    pass_result_col: str = 'pass_result',
    exclude_results: list = ['S']  # S = Sack (no airborne ball)
) -> pd.DataFrame:
    """
    Remove plays where the pass was not airborne (e.g., sacks).

    Args:
        df: Input DataFrame
        pass_result_col: Column name for pass result
        exclude_results: List of pass results to exclude

    Returns:
        pd.DataFrame: Filtered DataFrame without invalid plays
    """
    print("\nRemoving invalid plays...")

    initial_count = len(df)

    if pass_result_col in df.columns:
        # Remove excluded play types
        df_filtered = df[~df[pass_result_col].isin(exclude_results)].copy()

        filtered_count = len(df_filtered)
        removed_count = initial_count - filtered_count

        print(f"✅ Removed {removed_count:,} plays with results: {exclude_results}")
        print(f"  - Remaining plays: {filtered_count:,}")
    else:
        print(f"⚠️  Column '{pass_result_col}' not found, skipping filter")
        df_filtered = df.copy()

    return df_filtered


def add_temporal_features(
    df: pd.DataFrame,
    frame_col: str = 'frame_id',
    fps: float = 10.0
) -> pd.DataFrame:
    """
    Add temporal features based on frame numbers.

    Args:
        df: Input DataFrame
        frame_col: Column name for frame ID
        fps: Frames per second (default: 10 fps)

    Returns:
        pd.DataFrame: DataFrame with added temporal features:
            - time_since_throw: Seconds since pass was thrown
    """
    print("\nAdding temporal features...")

    # Calculate time in seconds
    # Note: frame_id in output data starts from 0 for each play
    df['time_since_throw'] = df[frame_col] / fps

    print(f"✅ Added temporal features (assuming {fps} fps)")
    print(f"  - Time range: {df['time_since_throw'].min():.2f}s to {df['time_since_throw'].max():.2f}s")

    return df


def simplify_coverage_type(
    df: pd.DataFrame,
    coverage_col: str = 'team_coverage_man_zone'
) -> pd.DataFrame:
    """
    Simplify coverage types into Man, Zone, or Unknown categories.

    The raw coverage_type column has values like 'MAN_COVERAGE' and 'ZONE_COVERAGE'.
    This function creates a simplified categorical column for easier analysis.

    Args:
        df: Input DataFrame
        coverage_col: Column name for coverage type

    Returns:
        pd.DataFrame: DataFrame with added column:
            - coverage_simplified: 'Man', 'Zone', or 'Unknown'
    """
    print("\nSimplifying coverage types...")

    if coverage_col not in df.columns:
        print(f"⚠️  Column '{coverage_col}' not found, skipping coverage simplification")
        df['coverage_simplified'] = 'Unknown'
        return df

    # Map coverage types to simplified categories
    def categorize_coverage(coverage):
        if pd.isna(coverage):
            return 'Unknown'
        elif 'MAN' in str(coverage).upper():
            return 'Man'
        elif 'ZONE' in str(coverage).upper():
            return 'Zone'
        else:
            return 'Unknown'

    df['coverage_simplified'] = df[coverage_col].apply(categorize_coverage)

    # Print distribution
    coverage_counts = df['coverage_simplified'].value_counts()
    total = len(df)

    print("✅ Coverage type simplification complete:")
    for coverage, count in coverage_counts.items():
        pct = (count / total) * 100
        print(f"  - {coverage}: {count:,} ({pct:.1f}%)")

    return df


def categorize_pass_outcome(
    df: pd.DataFrame,
    pass_result_col: str = 'pass_result'
) -> pd.DataFrame:
    """
    Categorize pass outcomes into Complete, Incomplete, or Intercepted.

    Raw pass_result values:
    - C: Complete
    - I: Incomplete
    - IN: Intercepted
    - S: Sack (should be filtered out earlier)
    - R: Run (should be filtered out earlier)

    Args:
        df: Input DataFrame
        pass_result_col: Column name for pass result

    Returns:
        pd.DataFrame: DataFrame with added column:
            - pass_outcome: 'Complete', 'Incomplete', 'Intercepted', or 'Other'
    """
    print("\nCategorizing pass outcomes...")

    if pass_result_col not in df.columns:
        print(f"⚠️  Column '{pass_result_col}' not found, skipping pass outcome categorization")
        df['pass_outcome'] = 'Unknown'
        return df

    # Map pass results to outcome categories
    outcome_map = {
        'C': 'Complete',
        'I': 'Incomplete',
        'IN': 'Intercepted',
        'S': 'Other',  # Sack (should be rare if filtered)
        'R': 'Other'   # Run (should be rare if filtered)
    }

    df['pass_outcome'] = df[pass_result_col].map(outcome_map).fillna('Other')

    # Print distribution
    outcome_counts = df['pass_outcome'].value_counts()
    total = len(df)

    print("✅ Pass outcome categorization complete:")
    for outcome, count in outcome_counts.items():
        pct = (count / total) * 100
        print(f"  - {outcome}: {count:,} ({pct:.1f}%)")

    return df


def categorize_pass_distance(
    df: pd.DataFrame,
    distance_col: str = 'distance_to_ball'
) -> pd.DataFrame:
    """
    Categorize pass distances into Short, Medium, or Deep.

    Categories based on common NFL definitions:
    - Short: < 10 yards
    - Medium: 10-20 yards
    - Deep: > 20 yards

    Args:
        df: Input DataFrame
        distance_col: Column name for distance to ball

    Returns:
        pd.DataFrame: DataFrame with added column:
            - pass_distance_category: 'Short', 'Medium', or 'Deep'
    """
    print("\nCategorizing pass distances...")

    if distance_col not in df.columns:
        print(f"⚠️  Column '{distance_col}' not found, skipping pass distance categorization")
        df['pass_distance_category'] = 'Unknown'
        return df

    # Categorize distances
    def categorize_distance(dist):
        if pd.isna(dist):
            return 'Unknown'
        elif dist < 10:
            return 'Short'
        elif dist <= 20:
            return 'Medium'
        else:
            return 'Deep'

    df['pass_distance_category'] = df[distance_col].apply(categorize_distance)

    # Print distribution
    distance_counts = df['pass_distance_category'].value_counts()
    total = len(df)

    print("✅ Pass distance categorization complete:")
    for category, count in distance_counts.items():
        pct = (count / total) * 100
        print(f"  - {category}: {count:,} ({pct:.1f}%)")

    return df


def parse_physical_attributes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Parse and convert physical attribute columns.

    Converts:
    - player_height from "6-1" format to height_inches
    - player_birth_date to age_years
    - Calculates BMI from height and weight

    Args:
        df: Input DataFrame with physical attribute columns

    Returns:
        pd.DataFrame: DataFrame with added physical metric columns
    """
    print("\nParsing physical attributes...")

    # Convert height "6-1" -> 73 inches
    def height_to_inches(height_str):
        if pd.isna(height_str):
            return None
        try:
            feet, inches = str(height_str).split('-')
            return int(feet) * 12 + int(inches)
        except:
            return None

    df['height_inches'] = df['player_height'].apply(height_to_inches)

    # Calculate age (assuming season is 2023)
    df['player_birth_date'] = pd.to_datetime(df['player_birth_date'], errors='coerce')
    season_year = 2023
    df['age_years'] = season_year - df['player_birth_date'].dt.year

    # Calculate BMI = weight_lbs / (height_inches^2) * 703
    df['bmi'] = (df['player_weight'] / (df['height_inches'] ** 2)) * 703

    print(f"✅ Parsed physical attributes for {len(df):,} observations")
    print(f"  - Height range: {df['height_inches'].min():.0f} to {df['height_inches'].max():.0f} inches")
    print(f"  - Age range: {df['age_years'].min():.0f} to {df['age_years'].max():.0f} years")
    print(f"  - BMI range: {df['bmi'].min():.1f} to {df['bmi'].max():.1f}")

    return df


def calculate_speed_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate frame-by-frame and aggregate speed metrics.

    Calculates per-player-play aggregates:
    - peak_speed: Maximum speed during play
    - avg_speed: Average speed during play
    - avg_acceleration: Average acceleration during play

    Args:
        df: Input DataFrame with 's' (speed) and 'a' (acceleration) columns

    Returns:
        pd.DataFrame: DataFrame with added speed metric columns
    """
    print("\nCalculating speed metrics...")

    # Group by player and play to calculate aggregates
    speed_agg = df.groupby(['game_id', 'play_id', 'nfl_id']).agg({
        's': ['max', 'mean'],  # peak speed, average speed
        'a': ['mean'],         # average acceleration
    }).reset_index()

    speed_agg.columns = ['game_id', 'play_id', 'nfl_id', 'peak_speed', 'avg_speed', 'avg_acceleration']

    # Merge back to original dataframe
    df = df.merge(speed_agg, on=['game_id', 'play_id', 'nfl_id'], how='left')

    print(f"✅ Calculated speed metrics for {len(df):,} observations")
    print(f"  - Peak speed range: {df['peak_speed'].min():.2f} to {df['peak_speed'].max():.2f} yds/s")
    print(f"  - Avg speed range: {df['avg_speed'].min():.2f} to {df['avg_speed'].max():.2f} yds/s")
    print(f"  - Avg acceleration range: {df['avg_acceleration'].min():.2f} to {df['avg_acceleration'].max():.2f} yds/s²")

    return df


def calculate_direction_change(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate directional change metrics to identify when defenders pivot toward ball.

    Calculates:
    - dir_change: Frame-to-frame change in movement direction (angular velocity)
    - angle_to_ball: Angle from defender to ball landing location
    - dir_toward_ball_diff: Difference between movement direction and ball direction

    Args:
        df: Input DataFrame with 'dir' (direction) column

    Returns:
        pd.DataFrame: DataFrame with added direction change metric columns
    """
    print("\nCalculating direction change metrics...")

    df = df.sort_values(['game_id', 'play_id', 'nfl_id', 'frame_id'])

    # Calculate frame-to-frame direction change
    df['dir_change'] = df.groupby(['game_id', 'play_id', 'nfl_id'])['dir'].diff().abs()

    # Wrap around 360 degrees (e.g., 359° to 1° is 2° change, not 358°)
    df['dir_change'] = df['dir_change'].apply(lambda x: min(x, 360 - x) if pd.notna(x) else x)

    # Calculate angle toward ball landing location
    df['angle_to_ball'] = np.degrees(np.arctan2(
        df['ball_land_y'] - df['y'],
        df['ball_land_x'] - df['x']
    ))

    # Difference between movement direction and ball direction
    # Small value = moving toward ball, large value = moving away
    df['dir_toward_ball_diff'] = (df['dir'] - df['angle_to_ball']).abs()
    df['dir_toward_ball_diff'] = df['dir_toward_ball_diff'].apply(lambda x: min(x, 360 - x) if pd.notna(x) else x)

    print(f"✅ Calculated direction metrics for {len(df):,} observations")
    print(f"  - Direction change range: {df['dir_change'].min():.1f}° to {df['dir_change'].max():.1f}°")
    print(f"  - Direction-to-ball diff range: {df['dir_toward_ball_diff'].min():.1f}° to {df['dir_toward_ball_diff'].max():.1f}°")

    return df


def add_categorical_features(
    df: pd.DataFrame,
    add_coverage: bool = True,
    add_outcome: bool = True,
    add_distance: bool = True
) -> pd.DataFrame:
    """
    Add all categorical features for analysis.

    This is a convenience function that applies all categorization functions.

    Args:
        df: Input DataFrame
        add_coverage: Whether to add simplified coverage type
        add_outcome: Whether to add pass outcome category
        add_distance: Whether to add pass distance category

    Returns:
        pd.DataFrame: DataFrame with added categorical features
    """
    print("\n" + "="*80)
    print("ADDING CATEGORICAL FEATURES (STEP 1.3)")
    print("="*80)

    if add_coverage:
        df = simplify_coverage_type(df)

    if add_outcome:
        df = categorize_pass_outcome(df)

    if add_distance:
        df = categorize_pass_distance(df)

    print("="*80)

    return df


def preprocess_defensive_positions(
    df_input: pd.DataFrame,
    df_output: pd.DataFrame,
    df_supp: Optional[pd.DataFrame] = None,
    filter_defense: bool = True,
    remove_sacks: bool = True,
    add_categories: bool = True
) -> pd.DataFrame:
    """
    Complete preprocessing pipeline for defensive positioning analysis.

    This is the main function that orchestrates all preprocessing steps:
    1. Merge input, output, and supplementary data
    2. Filter for defensive coverage players
    3. Remove invalid plays (sacks)
    4. Calculate relative positions (Step 1.2)
    5. Add temporal features (Step 1.2)
    6. Add categorical features (Step 1.3)

    Args:
        df_input: Input tracking data
        df_output: Output tracking data
        df_supp: Supplementary data (optional)
        filter_defense: Whether to filter for defensive coverage players
        remove_sacks: Whether to remove sack plays
        add_categories: Whether to add categorical features (Step 1.3)

    Returns:
        pd.DataFrame: Fully preprocessed DataFrame ready for analysis
    """
    print("\n" + "="*80)
    print("PREPROCESSING PIPELINE (STEPS 1.2 + 1.3)")
    print("="*80)

    # Step 1: Merge datasets
    df = merge_input_output(df_input, df_output, df_supp)

    # Step 2: Filter defensive players (if requested)
    if filter_defense:
        df = filter_defensive_players(df)

    # Step 3: Remove invalid plays (if requested)
    if remove_sacks and df_supp is not None:
        df = remove_invalid_plays(df)

    # Step 4: Calculate relative positions (Step 1.2)
    df = calculate_relative_positions(df)

    # Step 5: Add temporal features (Step 1.2)
    df = add_temporal_features(df)

    # Step 6: Add categorical features (Step 1.3)
    if add_categories:
        df = add_categorical_features(df)

    # Step 7: Parse physical attributes
    df = parse_physical_attributes(df)

    # Step 8: Calculate speed metrics
    df = calculate_speed_metrics(df)

    # Step 9: Calculate direction change metrics
    df = calculate_direction_change(df)

    print("\n" + "="*80)
    print("PREPROCESSING COMPLETE")
    print("="*80)
    print(f"Final dataset: {len(df):,} rows × {len(df.columns)} columns")
    print(f"Unique plays: {df.groupby(['game_id', 'play_id']).ngroups:,}")
    print(f"Unique players: {df['nfl_id'].nunique():,}")

    return df


def get_preprocessing_summary(df: pd.DataFrame) -> dict:
    """
    Generate summary statistics for preprocessed data.

    Args:
        df: Preprocessed DataFrame

    Returns:
        dict: Summary statistics
    """
    summary = {
        'total_observations': len(df),
        'unique_plays': df.groupby(['game_id', 'play_id']).ngroups,
        'unique_players': df['nfl_id'].nunique(),
        'memory_mb': df.memory_usage(deep=True).sum() / 1024**2,
        'distance_stats': {
            'min': df['distance_to_ball'].min(),
            'max': df['distance_to_ball'].max(),
            'mean': df['distance_to_ball'].mean(),
            'median': df['distance_to_ball'].median(),
            'std': df['distance_to_ball'].std()
        },
        'time_stats': {
            'min': df['time_since_throw'].min() if 'time_since_throw' in df.columns else None,
            'max': df['time_since_throw'].max() if 'time_since_throw' in df.columns else None,
            'mean': df['time_since_throw'].mean() if 'time_since_throw' in df.columns else None
        }
    }

    # Add pass result breakdown if available
    if 'pass_result' in df.columns:
        summary['pass_results'] = df['pass_result'].value_counts().to_dict()

    # Add coverage type breakdown if available
    if 'team_coverage_man_zone' in df.columns:
        summary['coverage_types'] = df['team_coverage_man_zone'].value_counts().to_dict()

    return summary


def print_preprocessing_summary(summary: dict):
    """
    Pretty print preprocessing summary.

    Args:
        summary: Summary dictionary from get_preprocessing_summary()
    """
    print("\n" + "="*80)
    print("PREPROCESSING SUMMARY")
    print("="*80)

    print(f"\nDataset Size:")
    print(f"  Total observations: {summary['total_observations']:,}")
    print(f"  Unique plays: {summary['unique_plays']:,}")
    print(f"  Unique players: {summary['unique_players']:,}")
    print(f"  Memory usage: {summary['memory_mb']:.2f} MB")

    print(f"\nDistance to Ball (yards):")
    dist = summary['distance_stats']
    print(f"  Min: {dist['min']:.2f}")
    print(f"  Max: {dist['max']:.2f}")
    print(f"  Mean: {dist['mean']:.2f}")
    print(f"  Median: {dist['median']:.2f}")
    print(f"  Std Dev: {dist['std']:.2f}")

    if summary['time_stats']['min'] is not None:
        print(f"\nTime Since Throw (seconds):")
        time = summary['time_stats']
        print(f"  Min: {time['min']:.2f}s")
        print(f"  Max: {time['max']:.2f}s")
        print(f"  Mean: {time['mean']:.2f}s")

    if 'pass_results' in summary:
        print(f"\nPass Results:")
        for result, count in sorted(summary['pass_results'].items()):
            pct = (count / summary['total_observations']) * 100
            print(f"  {result}: {count:,} ({pct:.1f}%)")

    if 'coverage_types' in summary:
        print(f"\nCoverage Types:")
        for coverage, count in sorted(summary['coverage_types'].items()):
            pct = (count / summary['total_observations']) * 100
            print(f"  {coverage}: {count:,} ({pct:.1f}%)")

    print("="*80)


def load_and_preprocess_data(
    weeks: Optional[list] = None,
    use_cache: bool = True,
    filter_defense: bool = True,
    remove_sacks: bool = True,
    add_categories: bool = True,
    save_output: bool = True,
    output_name: Optional[str] = None
) -> pd.DataFrame:
    """
    High-level helper function to load, preprocess, and optionally save data.

    This function combines the entire workflow:
    1. Load raw data (input, output, supplementary)
    2. Run preprocessing pipeline (Steps 1.2 & 1.3)
    3. Save preprocessed data to cache (optional)

    Args:
        weeks: List of week numbers (1-18). If None, loads all weeks.
        use_cache: Whether to use cached raw data files
        filter_defense: Whether to filter for defensive coverage players
        remove_sacks: Whether to remove sack plays
        add_categories: Whether to add categorical features (Step 1.3)
        save_output: Whether to save preprocessed data to cache
        output_name: Custom name for output file. If None, auto-generates name.

    Returns:
        pd.DataFrame: Fully preprocessed DataFrame ready for analysis

    Example:
        # Process Week 1 only
        df = load_and_preprocess_data(weeks=[1])

        # Process all 18 weeks
        df = load_and_preprocess_data()

        # Process weeks 1-4 without saving
        df = load_and_preprocess_data(weeks=[1,2,3,4], save_output=False)
    """
    from .data_loader import load_data
    from .utils import save_to_parquet

    print("\n" + "="*80)
    print("LOAD AND PREPROCESS DATA")
    print("="*80)
    print(f"Weeks: {weeks if weeks else 'All (1-18)'}")
    print(f"Filter defense: {filter_defense}")
    print(f"Remove sacks: {remove_sacks}")
    print(f"Add categories: {add_categories}")
    print(f"Save output: {save_output}")
    print("="*80)

    # Step 1: Load raw data
    print("\n[Step 1/3] Loading raw data...")
    df_input, df_output, df_supp = load_data(weeks=weeks, use_cache=use_cache)

    # Step 2: Run preprocessing pipeline
    print("\n[Step 2/3] Running preprocessing pipeline...")
    df_processed = preprocess_defensive_positions(
        df_input=df_input,
        df_output=df_output,
        df_supp=df_supp,
        filter_defense=filter_defense,
        remove_sacks=remove_sacks,
        add_categories=add_categories
    )

    # Step 3: Save preprocessed data (if requested)
    if save_output:
        print("\n[Step 3/3] Saving preprocessed data...")

        # Generate output filename if not provided
        if output_name is None:
            if weeks is None:
                week_str = "all_weeks"
            elif len(weeks) == 1:
                week_str = f"week_{weeks[0]}"
            else:
                week_str = f"weeks_{'_'.join(map(str, weeks))}"
            output_name = f"preprocessed_{week_str}"

        save_to_parquet(df_processed, output_name, subdir='processed')
    else:
        print("\n[Step 3/3] Skipping save (save_output=False)")

    print("\n" + "="*80)
    print("WORKFLOW COMPLETE")
    print("="*80)

    return df_processed


def batch_process_weeks(
    week_batches: list,
    save_individual: bool = True,
    combine_all: bool = True,
    **kwargs
) -> Optional[pd.DataFrame]:
    """
    Process multiple weeks in batches and optionally combine them.

    This function is useful for processing large datasets week-by-week
    to manage memory usage, then optionally combining into a single dataset.

    Args:
        week_batches: List of week lists. E.g., [[1,2,3], [4,5,6], ...]
                     Use [[w] for w in range(1, 19)] for individual weeks
        save_individual: Whether to save each batch separately
        combine_all: Whether to combine all batches into single DataFrame
        **kwargs: Additional arguments passed to load_and_preprocess_data()

    Returns:
        pd.DataFrame: Combined DataFrame if combine_all=True, else None

    Example:
        # Process weeks individually (memory efficient)
        batch_process_weeks(
            week_batches=[[w] for w in range(1, 19)],
            save_individual=True,
            combine_all=False
        )

        # Process in batches of 3 weeks, then combine
        df_all = batch_process_weeks(
            week_batches=[[1,2,3], [4,5,6], [7,8,9], [10,11,12],
                         [13,14,15], [16,17,18]],
            save_individual=True,
            combine_all=True
        )
    """
    from .utils import save_to_parquet

    print("\n" + "="*80)
    print("BATCH PROCESSING WEEKS")
    print("="*80)
    print(f"Number of batches: {len(week_batches)}")
    print(f"Save individual: {save_individual}")
    print(f"Combine all: {combine_all}")
    print("="*80)

    processed_dfs = []

    for i, weeks in enumerate(week_batches, 1):
        print(f"\n{'='*80}")
        print(f"PROCESSING BATCH {i}/{len(week_batches)}: Weeks {weeks}")
        print(f"{'='*80}")

        # Process this batch
        df_batch = load_and_preprocess_data(
            weeks=weeks,
            save_output=save_individual,
            **kwargs
        )

        # Store for combining (if requested)
        if combine_all:
            processed_dfs.append(df_batch)

        print(f"\n✅ Batch {i}/{len(week_batches)} complete: {len(df_batch):,} rows")

    # Combine all batches if requested
    if combine_all:
        print("\n" + "="*80)
        print("COMBINING ALL BATCHES")
        print("="*80)

        df_combined = pd.concat(processed_dfs, ignore_index=True)

        print(f"✅ Combined {len(processed_dfs)} batches:")
        print(f"  - Total rows: {len(df_combined):,}")
        print(f"  - Unique plays: {df_combined.groupby(['game_id', 'play_id']).ngroups:,}")
        print(f"  - Memory usage: {df_combined.memory_usage(deep=True).sum() / 1024**2:.2f} MB")

        # Save combined dataset
        print("\nSaving combined dataset...")
        save_to_parquet(df_combined, 'preprocessed_all_weeks', subdir='processed')

        print("="*80)
        return df_combined
    else:
        print("\n" + "="*80)
        print("BATCH PROCESSING COMPLETE")
        print("="*80)
        return None
