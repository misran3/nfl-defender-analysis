from pathlib import Path
from typing import Optional, List, Tuple

import pandas as pd

from .data_validator import DataValidator
from .utils import (
    get_data_dir,
    list_input_files,
    list_output_files,
    create_progress_bar,
    save_to_parquet,
    load_from_parquet,
    cache_exists,
    optimize_dtypes
)


class NFLDataLoader:
    """
    Data loader for NFL Big Data Bowl 2026 tracking data.

    Handles loading, caching, and validation of input, output, and supplementary datasets.
    """

    def __init__(
        self,
        data_dir: Optional[Path] = None,
        use_cache: bool = True,
        validate: bool = True
    ):
        """
        Initialize the data loader.

        Args:
            data_dir: Path to data directory. If None, uses default.
            use_cache: Whether to use cached Parquet files
            validate: Whether to run data validation after loading
        """
        self.data_dir = data_dir if data_dir else get_data_dir()
        self.use_cache = use_cache
        self.validate = validate
        self.validator = DataValidator(strict=False)

    def load_input_data(
        self,
        weeks: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Load input tracking data (before pass is thrown).

        Args:
            weeks: List of week numbers (1-18). If None, loads all weeks.

        Returns:
            pd.DataFrame: Combined input tracking data
        """
        cache_name = self._get_cache_name("input", weeks)

        # Try to load from cache
        if self.use_cache and cache_exists(cache_name):
            print("Loading input data from cache...")
            df = load_from_parquet(cache_name)
            if df is not None:
                if self.validate:
                    self.validator.validate_input_data(df)
                return df

        # Load from CSV files
        print("Loading input data from CSV files...")
        input_files = list_input_files(weeks)

        if not input_files:
            raise FileNotFoundError("No input files found")

        print(f"Found {len(input_files)} input files")

        dfs = []
        for file in create_progress_bar(input_files, desc="Loading input files"):
            df_chunk = pd.read_csv(file)
            dfs.append(df_chunk)

        # Combine all dataframes
        df = pd.concat(dfs, ignore_index=True)
        print(f"\nLoaded {len(df):,} rows from input files")

        # Optimize memory
        df = optimize_dtypes(df)

        # Validate
        if self.validate:
            self.validator.validate_input_data(df)

        # Cache the result
        if self.use_cache:
            save_to_parquet(df, cache_name)

        return df

    def load_output_data(
        self,
        weeks: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Load output tracking data (after pass is thrown).

        Args:
            weeks: List of week numbers (1-18). If None, loads all weeks.

        Returns:
            pd.DataFrame: Combined output tracking data
        """
        cache_name = self._get_cache_name("output", weeks)

        # Try to load from cache
        if self.use_cache and cache_exists(cache_name):
            print("Loading output data from cache...")
            df = load_from_parquet(cache_name)
            if df is not None:
                if self.validate:
                    self.validator.validate_output_data(df)
                return df

        # Load from CSV files
        print("Loading output data from CSV files...")
        output_files = list_output_files(weeks)

        if not output_files:
            raise FileNotFoundError("No output files found")

        print(f"Found {len(output_files)} output files")

        dfs = []
        for file in create_progress_bar(output_files, desc="Loading output files"):
            df_chunk = pd.read_csv(file)
            dfs.append(df_chunk)

        # Combine all dataframes
        df = pd.concat(dfs, ignore_index=True)
        print(f"\nLoaded {len(df):,} rows from output files")

        # Optimize memory
        df = optimize_dtypes(df)

        # Validate
        if self.validate:
            self.validator.validate_output_data(df)

        # Cache the result
        if self.use_cache:
            save_to_parquet(df, cache_name)

        return df

    def load_supplementary_data(self) -> pd.DataFrame:
        """
        Load supplementary play-level data.

        Returns:
            pd.DataFrame: Supplementary data with play context
        """
        cache_name = "supplementary"

        # Try to load from cache
        if self.use_cache and cache_exists(cache_name):
            print("Loading supplementary data from cache...")
            df = load_from_parquet(cache_name)
            if df is not None:
                if self.validate:
                    self.validator.validate_supplementary_data(df)
                return df

        # Load from CSV
        print("Loading supplementary data from CSV...")
        supp_file = self.data_dir / "supplementary_data.csv"

        if not supp_file.exists():
            raise FileNotFoundError(f"Supplementary file not found: {supp_file}")

        # Specify dtypes for columns that pandas might infer inconsistently
        dtype_spec = {
            'play_action': 'boolean',  # Column 25 - has True/False values
            'play_nullified_by_penalty': 'string'  # Has Y/N values
        }

        df = pd.read_csv(supp_file, dtype=dtype_spec)
        print(f"Loaded {len(df):,} rows from supplementary file")

        # Optimize memory
        df = optimize_dtypes(df)

        # Validate
        if self.validate:
            self.validator.validate_supplementary_data(df)

        # Cache the result
        if self.use_cache:
            save_to_parquet(df, cache_name)

        return df

    def load_all_data(
        self,
        weeks: Optional[List[int]] = None
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Load all three datasets (input, output, supplementary).

        Args:
            weeks: List of week numbers (1-18). If None, loads all weeks.

        Returns:
            Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
                (input_df, output_df, supplementary_df)
        """
        print("\n" + "="*80)
        print("LOADING ALL DATASETS")
        print("="*80)

        # Load input data
        print("\n[1/3] Loading input data...")
        df_input = self.load_input_data(weeks)

        # Load output data
        print("\n[2/3] Loading output data...")
        df_output = self.load_output_data(weeks)

        # Load supplementary data
        print("\n[3/3] Loading supplementary data...")
        df_supp = self.load_supplementary_data()

        # Validate merge compatibility
        if self.validate:
            print("\n" + "="*80)
            self.validator.validate_merge_compatibility(df_input, df_output, df_supp)

        print("\n" + "="*80)
        print("DATA LOADING COMPLETE")
        print("="*80)
        print(f"Input data: {len(df_input):,} rows")
        print(f"Output data: {len(df_output):,} rows")
        print(f"Supplementary data: {len(df_supp):,} rows")

        return df_input, df_output, df_supp

    def _get_cache_name(
        self,
        dataset_type: str,
        weeks: Optional[List[int]]
    ) -> str:
        """
        Generate cache filename based on loading parameters.

        Args:
            dataset_type: 'input' or 'output'
            weeks: Week numbers loaded

        Returns:
            str: Cache filename (without extension)
        """
        if weeks is None:
            week_str = "all_weeks"
        else:
            week_str = f"weeks_{'_'.join(map(str, weeks))}"

        return f"{dataset_type}_{week_str}_full"


def load_data(weeks: Optional[List[int]] = None, use_cache: bool = True, validate: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load NFL tracking data (all weeks or specified weeks).

    Args:
        weeks: List of week numbers (1-18). If None, loads all weeks.
        use_cache: Whether to use cached Parquet files
        validate: Whether to run data validation after loading

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
            (input_df, output_df, supplementary_df)
    """
    loader = NFLDataLoader(use_cache=use_cache, validate=validate)
    return loader.load_all_data(weeks=weeks)


def get_data_summary(
    df_input: pd.DataFrame,
    df_output: pd.DataFrame,
    df_supp: pd.DataFrame
) -> dict:
    """
    Generate summary statistics for loaded datasets.

    Args:
        df_input: Input DataFrame
        df_output: Output DataFrame
        df_supp: Supplementary DataFrame

    Returns:
        dict: Summary statistics
    """
    summary = {
        'input': {
            'rows': len(df_input),
            'columns': len(df_input.columns),
            'memory_mb': df_input.memory_usage(deep=True).sum() / 1024**2,
            'unique_games': df_input['game_id'].nunique(),
            'unique_plays': df_input.groupby(['game_id', 'play_id']).ngroups,
            'unique_players': df_input['nfl_id'].nunique(),
            'defensive_players': (df_input['player_side'] == 'Defense').sum(),
            'offensive_players': (df_input['player_side'] == 'Offense').sum(),
        },
        'output': {
            'rows': len(df_output),
            'columns': len(df_output.columns),
            'memory_mb': df_output.memory_usage(deep=True).sum() / 1024**2,
            'unique_games': df_output['game_id'].nunique(),
            'unique_plays': df_output.groupby(['game_id', 'play_id']).ngroups,
            'unique_players': df_output['nfl_id'].nunique(),
        },
        'supplementary': {
            'rows': len(df_supp),
            'columns': len(df_supp.columns),
            'memory_mb': df_supp.memory_usage(deep=True).sum() / 1024**2,
            'unique_games': df_supp['game_id'].nunique(),
            'complete_passes': (df_supp['pass_result'] == 'C').sum() if 'pass_result' in df_supp.columns else 0,
            'incomplete_passes': (df_supp['pass_result'] == 'I').sum() if 'pass_result' in df_supp.columns else 0,
            'interceptions': (df_supp['pass_result'] == 'IN').sum() if 'pass_result' in df_supp.columns else 0,
        }
    }

    return summary


def print_data_summary(summary: dict):
    """
    Pretty print data summary.

    Args:
        summary: Summary dictionary from get_data_summary()
    """
    print("\n" + "="*80)
    print("DATA SUMMARY")
    print("="*80)

    for dataset_name, stats in summary.items():
        print(f"\n{dataset_name.upper()} DATA:")
        for key, value in stats.items():
            key_formatted = key.replace('_', ' ').title()
            if isinstance(value, float):
                print(f"  {key_formatted}: {value:,.2f}")
            else:
                print(f"  {key_formatted}: {value:,}")

    print("="*80)
