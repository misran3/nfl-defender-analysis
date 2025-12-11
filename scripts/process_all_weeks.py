"""
Script to process all 18 weeks of NFL data using the batch processing helper.

This script can be run from the command line to preprocess all weeks efficiently.
Usage:
    python scripts/process_all_weeks.py

The script will:
1. Process each week individually (memory efficient)
2. Save each week's preprocessed data to cache
3. Combine all weeks into a single dataset
4. Save the combined dataset
"""

import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / 'src'))

from src.feature_engineering import batch_process_weeks

# Option 1: Process all weeks at once (requires more memory)
# Uncomment if you have sufficient RAM (16GB+)
# from src.feature_engineering import load_and_preprocess_data


def main():
    """Process all 18 weeks of data."""

    print("\n" + "="*80)
    print("NFL BIG DATA BOWL 2026 - BATCH PREPROCESSING")
    print("="*80)
    print("This script will process all 18 weeks of the 2023 season")
    print("="*80)

    # Option 1: Process all weeks at once (requires more memory)
    # Uncomment if you have sufficient RAM (16GB+)
    # print("\nProcessing all 18 weeks at once...")
    # df_all = load_and_preprocess_data(weeks=None)

    # Option 2: Process in batches of 3 weeks (recommended)
    print("\nProcessing weeks in batches of 3...")
    week_batches = [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9],
        [10, 11, 12],
        [13, 14, 15],
        [16, 17, 18]
    ]

    df_all = batch_process_weeks(
        week_batches=week_batches,
        save_individual=True,  # Save each batch
        combine_all=True,      # Combine into single dataset
        use_cache=True,        # Use cached raw data
        filter_defense=True,   # Filter defensive coverage players
        remove_sacks=True,     # Remove sack plays
        add_categories=True    # Add Step 1.3 categorical features
    )

    print("\n" + "="*80)
    print("PROCESSING COMPLETE!")
    print("="*80)
    print(f"Final dataset: {len(df_all):,} rows")
    print(f"Unique plays: {df_all.groupby(['game_id', 'play_id']).ngroups:,}")
    print(f"Memory usage: {df_all.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print("\nPreprocessed data saved to:")
    print("  - Individual batches: cache/processed/preprocessed_weeks_*.parquet")
    print("  - Combined dataset: cache/processed/preprocessed_all_weeks.parquet")
    print("="*80)


if __name__ == "__main__":
    main()
