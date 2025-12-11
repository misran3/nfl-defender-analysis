from pathlib import Path
from typing import Optional, List

import pandas as pd
from tqdm import tqdm

from .config import DATA_DIR, TRAIN_DIR, OUTPUT_DIR, CACHE_DIR


def get_project_root() -> Path:
    """
    Get the project root directory.

    Returns:
        Path: Path to the project root directory
    """
    return Path(__file__).parent.parent


def get_data_dir() -> Path:
    """
    Get the data directory path.

    Returns:
        Path: Path to the data directory
    """
    return get_project_root() / DATA_DIR


def get_train_dir() -> Path:
    """
    Get the training data directory path.

    Returns:
        Path: Path to the train directory
    """
    return get_project_root() / TRAIN_DIR


def get_output_dir() -> Path:
    """
    Get the output directory path, creating it if it doesn't exist.

    Returns:
        Path: Path to the outputs directory
    """
    output_dir = get_project_root() / OUTPUT_DIR
    output_dir.mkdir(exist_ok=True)
    return output_dir


def get_cache_dir() -> Path:
    """
    Get the cache directory for preprocessed data, creating it if it doesn't exist.

    Returns:
        Path: Path to the cache directory
    """
    cache_dir = get_project_root() / CACHE_DIR
    cache_dir.mkdir(exist_ok=True)
    return cache_dir


def list_input_files(weeks: Optional[List[int]] = None) -> List[Path]:
    """
    List all input CSV files for specified weeks.

    Args:
        weeks: List of week numbers (1-18). If None, returns all weeks.

    Returns:
        List[Path]: Sorted list of input file paths
    """
    train_dir = get_train_dir()

    if weeks is None:
        # Get all input files
        files = sorted(train_dir.glob("input_2023_w*.csv"))
    else:
        # Get specific weeks
        files = []
        for week in weeks:
            week_str = f"{week:02d}"
            file_path = train_dir / f"input_2023_w{week_str}.csv"
            if file_path.exists():
                files.append(file_path)
            else:
                print(f"Warning: File not found for week {week}: {file_path}")

    return files


def list_output_files(weeks: Optional[List[int]] = None) -> List[Path]:
    """
    List all output CSV files for specified weeks.

    Args:
        weeks: List of week numbers (1-18). If None, returns all weeks.

    Returns:
        List[Path]: Sorted list of output file paths
    """
    train_dir = get_train_dir()

    if weeks is None:
        # Get all output files
        files = sorted(train_dir.glob("output_2023_w*.csv"))
    else:
        # Get specific weeks
        files = []
        for week in weeks:
            week_str = f"{week:02d}"
            file_path = train_dir / f"output_2023_w{week_str}.csv"
            if file_path.exists():
                files.append(file_path)
            else:
                print(f"Warning: File not found for week {week}: {file_path}")

    return files


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Optimize DataFrame memory usage by downcasting numeric types.

    Args:
        df: Input DataFrame

    Returns:
        pd.DataFrame: DataFrame with optimized dtypes
    """
    original_memory = df.memory_usage(deep=True).sum() / 1024**2

    # Downcast integers
    int_cols = df.select_dtypes(include=['int64']).columns
    for col in int_cols:
        df[col] = pd.to_numeric(df[col], downcast='integer')

    # Downcast floats
    float_cols = df.select_dtypes(include=['float64']).columns
    for col in float_cols:
        df[col] = pd.to_numeric(df[col], downcast='float')

    optimized_memory = df.memory_usage(deep=True).sum() / 1024**2

    print(f"Memory optimized: {original_memory:.2f} MB -> {optimized_memory:.2f} MB "
          f"(Reduction: {(1 - optimized_memory/original_memory)*100:.1f}%)")

    return df


def save_to_parquet(df: pd.DataFrame, filename: str, subdir: str = None) -> Path:
    """
    Save DataFrame to Parquet format in the cache directory.

    Args:
        df: DataFrame to save
        filename: Name of the output file (without extension)
        subdir: Optional subdirectory within cache

    Returns:
        Path: Path to the saved file
    """
    cache_dir = get_cache_dir()

    if subdir:
        save_dir = cache_dir / subdir
        save_dir.mkdir(exist_ok=True)
    else:
        save_dir = cache_dir

    filepath = save_dir / f"{filename}.parquet"
    df.to_parquet(filepath, index=False, engine='pyarrow', compression='snappy')

    file_size = filepath.stat().st_size / 1024**2
    print(f"Saved to: {filepath} ({file_size:.2f} MB)")

    return filepath


def load_from_parquet(filename: str, subdir: str = None) -> Optional[pd.DataFrame]:
    """
    Load DataFrame from Parquet format in the cache directory.

    Args:
        filename: Name of the file to load (without extension)
        subdir: Optional subdirectory within cache

    Returns:
        pd.DataFrame or None: Loaded DataFrame, or None if file doesn't exist
    """
    cache_dir = get_cache_dir()

    if subdir:
        load_dir = cache_dir / subdir
    else:
        load_dir = cache_dir

    filepath = load_dir / f"{filename}.parquet"

    if filepath.exists():
        print(f"Loading from cache: {filepath}")
        return pd.read_parquet(filepath, engine='pyarrow')
    else:
        return None


def cache_exists(filename: str, subdir: str = None) -> bool:
    """
    Check if a cached Parquet file exists.

    Args:
        filename: Name of the file (without extension)
        subdir: Optional subdirectory within cache

    Returns:
        bool: True if file exists, False otherwise
    """
    cache_dir = get_cache_dir()

    if subdir:
        check_dir = cache_dir / subdir
    else:
        check_dir = cache_dir

    filepath = check_dir / f"{filename}.parquet"
    return filepath.exists()


def print_dataframe_info(df: pd.DataFrame, name: str = "DataFrame"):
    """
    Print detailed information about a DataFrame.

    Args:
        df: DataFrame to inspect
        name: Name of the DataFrame for display
    """
    print(f"\n{'='*80}")
    print(f"{name} Information")
    print(f"{'='*80}")
    print(f"Shape: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    print(f"\nColumns: {df.columns.tolist()}")
    print(f"\nData types:")
    print(df.dtypes)
    print(f"\nMissing values:")
    missing = df.isnull().sum()
    if missing.sum() > 0:
        print(missing[missing > 0])
    else:
        print("No missing values")
    print(f"\nFirst 3 rows:")
    print(df.head(3))
    print("="*80)


def create_progress_bar(iterable, desc: str = "Processing", **kwargs):
    """
    Create a tqdm progress bar with consistent styling.

    Args:
        iterable: Iterable to wrap
        desc: Description text
        **kwargs: Additional tqdm arguments

    Returns:
        tqdm: Configured progress bar
    """
    return tqdm(iterable, desc=desc, unit="file", **kwargs)
