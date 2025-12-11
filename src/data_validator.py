from typing import List, Dict, Optional

import pandas as pd


class ValidationError(Exception):
    """Custom exception for data validation errors."""
    pass


class DataValidator:
    """Validator class for NFL tracking data."""

    # Expected columns for each dataset type
    EXPECTED_INPUT_COLUMNS = [
        'game_id', 'play_id', 'player_to_predict', 'nfl_id', 'frame_id',
        'play_direction', 'absolute_yardline_number', 'player_name',
        'player_height', 'player_weight', 'player_birth_date', 'player_position',
        'player_side', 'player_role', 'x', 'y', 's', 'a', 'dir', 'o',
        'num_frames_output', 'ball_land_x', 'ball_land_y'
    ]

    EXPECTED_OUTPUT_COLUMNS = [
        'game_id', 'play_id', 'nfl_id', 'frame_id', 'x', 'y'
    ]

    EXPECTED_SUPPLEMENTARY_COLUMNS = [
        'game_id', 'play_id', 'season', 'week', 'game_date', 'pass_result',
        'team_coverage_man_zone', 'team_coverage_type', 'offense_formation'
        # Note: Supplementary has 41 columns, listing key ones for validation
    ]

    # Valid categorical values
    VALID_PLAYER_SIDES = ['Defense', 'Offense']
    VALID_PLAYER_ROLES = ['Defensive Coverage', 'Targeted Receiver', 'Passer', 'Other Route Runner']
    VALID_PLAY_DIRECTIONS = ['left', 'right']
    VALID_PASS_RESULTS = ['C', 'I', 'IN', 'S', 'R']  # Complete, Incomplete, Interception, Sack, Run
    VALID_COVERAGE_TYPES = ['MAN_COVERAGE', 'ZONE_COVERAGE']

    # Coordinate system bounds
    # Note: Allow buffer for out-of-bounds plays (players/ball can go beyond field)
    # Actual field: 0-120 x 0-53.3, but out-of-bounds plays can extend beyond
    X_MIN, X_MAX = -10, 130  # Allow ~10 yard buffer for out-of-bounds
    Y_MIN, Y_MAX = -10, 60   # Allow ~7 yard buffer for sidelines

    def __init__(self, strict: bool = False):
        """
        Initialize validator.

        Args:
            strict: If True, raises exceptions on validation failures.
                   If False, only prints warnings.
        """
        self.strict = strict
        self.errors = []
        self.warnings = []

    def _add_error(self, message: str):
        """Add an error message."""
        self.errors.append(message)
        if self.strict:
            raise ValidationError(message)
        else:
            print(f"ERROR: {message}")

    def _add_warning(self, message: str):
        """Add a warning message."""
        self.warnings.append(message)
        print(f"WARNING: {message}")

    def reset(self):
        """Reset error and warning lists."""
        self.errors = []
        self.warnings = []

    def validate_columns(
        self,
        df: pd.DataFrame,
        expected_columns: List[str],
        dataset_name: str = "Dataset"
    ) -> bool:
        """
        Validate that DataFrame contains expected columns.

        Args:
            df: DataFrame to validate
            expected_columns: List of expected column names
            dataset_name: Name of dataset for error messages

        Returns:
            bool: True if validation passes
        """
        missing_cols = set(expected_columns) - set(df.columns)
        extra_cols = set(df.columns) - set(expected_columns)

        if missing_cols:
            self._add_error(f"{dataset_name}: Missing columns: {missing_cols}")
            return False

        if extra_cols:
            self._add_warning(f"{dataset_name}: Extra columns found: {extra_cols}")

        return True

    def validate_no_nulls(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
        dataset_name: str = "Dataset"
    ) -> bool:
        """
        Validate that specified columns have no null values.

        Args:
            df: DataFrame to validate
            columns: List of columns to check. If None, checks all columns.
            dataset_name: Name of dataset for error messages

        Returns:
            bool: True if validation passes
        """
        if columns is None:
            columns = df.columns

        null_counts = df[columns].isnull().sum()
        null_cols = null_counts[null_counts > 0]

        if len(null_cols) > 0:
            self._add_error(
                f"{dataset_name}: Found null values:\n{null_cols}"
            )
            return False

        return True

    def validate_dtypes(
        self,
        df: pd.DataFrame,
        dtype_map: Dict[str, str],
        dataset_name: str = "Dataset"
    ) -> bool:
        """
        Validate that columns have expected data types.

        Args:
            df: DataFrame to validate
            dtype_map: Dictionary mapping column names to expected dtype strings
            dataset_name: Name of dataset for error messages

        Returns:
            bool: True if validation passes
        """
        mismatches = []
        for col, expected_dtype in dtype_map.items():
            if col in df.columns:
                actual_dtype = str(df[col].dtype)
                if expected_dtype not in actual_dtype:
                    mismatches.append(f"{col}: expected {expected_dtype}, got {actual_dtype}")

        if mismatches:
            self._add_warning(
                f"{dataset_name}: Data type mismatches:\n  " + "\n  ".join(mismatches)
            )
            return False

        return True

    def validate_categorical_values(
        self,
        df: pd.DataFrame,
        column: str,
        valid_values: List[str],
        dataset_name: str = "Dataset",
        allow_null: bool = False
    ) -> bool:
        """
        Validate that a categorical column contains only valid values.

        Args:
            df: DataFrame to validate
            column: Column name to check
            valid_values: List of valid categorical values
            dataset_name: Name of dataset for error messages
            allow_null: If True, allows NaN/None values in the column

        Returns:
            bool: True if validation passes
        """
        if column not in df.columns:
            self._add_warning(f"{dataset_name}: Column '{column}' not found")
            return False

        # Get unique values, excluding NaN if allow_null is True
        if allow_null:
            unique_vals = df[column].dropna().unique()
        else:
            unique_vals = df[column].unique()

        # Remove NaN from comparison (numpy NaN != NaN, so filter it out)
        unique_vals = [v for v in unique_vals if pd.notna(v)]

        invalid_vals = set(unique_vals) - set(valid_values)

        if invalid_vals:
            self._add_warning(
                f"{dataset_name}: Invalid values in '{column}': {invalid_vals}"
            )
            return False

        return True

    def validate_coordinate_bounds(
        self,
        df: pd.DataFrame,
        dataset_name: str = "Dataset"
    ) -> bool:
        """
        Check that x, y coordinates are within reasonable bounds.
        Reports out-of-bounds coordinates as informational warnings.

        Args:
            df: DataFrame to validate
            dataset_name: Name of dataset for error messages

        Returns:
            bool: Always returns True (out-of-bounds is not a validation failure)
        """
        # Check for coordinates beyond field boundaries (0-120 x 0-53.3)
        field_violations = []

        if 'x' in df.columns:
            x_out_of_field = ((df['x'] < 0) | (df['x'] > 120)).sum()
            if x_out_of_field > 0:
                field_violations.append(f"  - {x_out_of_field:,} x coordinates outside field [0, 120]")

        if 'y' in df.columns:
            y_out_of_field = ((df['y'] < 0) | (df['y'] > 53.3)).sum()
            if y_out_of_field > 0:
                field_violations.append(f"  - {y_out_of_field:,} y coordinates outside field [0, 53.3]")

        if field_violations:
            print("  ℹ️  Note: Some coordinates are out of bounds (expected for some plays):")
            for violation in field_violations:
                print(violation)

        # Check for extreme outliers (beyond reasonable buffer)
        extreme_violations = []

        if 'x' in df.columns:
            x_extreme = ((df['x'] < self.X_MIN) | (df['x'] > self.X_MAX)).sum()
            if x_extreme > 0:
                extreme_violations.append(f"  - {x_extreme:,} x coordinates beyond reasonable bounds [{self.X_MIN}, {self.X_MAX}]")

        if 'y' in df.columns:
            y_extreme = ((df['y'] < self.Y_MIN) | (df['y'] > self.Y_MAX)).sum()
            if y_extreme > 0:
                extreme_violations.append(f"  - {y_extreme:,} y coordinates beyond reasonable bounds [{self.Y_MIN}, {self.Y_MAX}]")

        if extreme_violations:
            self._add_warning(
                f"{dataset_name}: Extreme coordinate violations:\n" + "\n".join(extreme_violations)
            )
            return False

        return True

    def validate_input_data(self, df: pd.DataFrame) -> bool:
        """
        Comprehensive validation for input tracking data.

        Args:
            df: Input DataFrame to validate

        Returns:
            bool: True if all validations pass
        """
        print("\nValidating Input Data...")
        self.reset()

        all_passed = True

        # Check columns
        all_passed &= self.validate_columns(df, self.EXPECTED_INPUT_COLUMNS, "Input Data")

        # Check critical columns for nulls
        critical_cols = ['game_id', 'play_id', 'nfl_id', 'x', 'y', 'ball_land_x', 'ball_land_y']
        all_passed &= self.validate_no_nulls(df, critical_cols, "Input Data")

        # Check categorical values
        if 'player_side' in df.columns:
            all_passed &= self.validate_categorical_values(
                df, 'player_side', self.VALID_PLAYER_SIDES, "Input Data"
            )

        if 'player_role' in df.columns:
            all_passed &= self.validate_categorical_values(
                df, 'player_role', self.VALID_PLAYER_ROLES, "Input Data"
            )

        if 'play_direction' in df.columns:
            all_passed &= self.validate_categorical_values(
                df, 'play_direction', self.VALID_PLAY_DIRECTIONS, "Input Data"
            )

        # Check coordinate bounds
        all_passed &= self.validate_coordinate_bounds(df, "Input Data")

        # Check for duplicates
        dup_count = df.duplicated(subset=['game_id', 'play_id', 'nfl_id', 'frame_id']).sum()
        if dup_count > 0:
            self._add_warning(f"Input Data: Found {dup_count:,} duplicate rows")

        if all_passed:
            print("✅ Input data validation passed")
        else:
            print("❌ Input data validation completed with issues")

        return all_passed

    def validate_output_data(self, df: pd.DataFrame) -> bool:
        """
        Comprehensive validation for output tracking data.

        Args:
            df: Output DataFrame to validate

        Returns:
            bool: True if all validations pass
        """
        print("\nValidating Output Data...")
        self.reset()

        all_passed = True

        # Check columns
        all_passed &= self.validate_columns(df, self.EXPECTED_OUTPUT_COLUMNS, "Output Data")

        # Check for nulls
        all_passed &= self.validate_no_nulls(df, columns=None, dataset_name="Output Data")

        # Check coordinate bounds
        all_passed &= self.validate_coordinate_bounds(df, "Output Data")

        # Check for duplicates
        dup_count = df.duplicated(subset=['game_id', 'play_id', 'nfl_id', 'frame_id']).sum()
        if dup_count > 0:
            self._add_warning(f"Output Data: Found {dup_count:,} duplicate rows")

        if all_passed:
            print("✅ Output data validation passed")
        else:
            print("❌ Output data validation completed with issues")

        return all_passed

    def validate_supplementary_data(self, df: pd.DataFrame) -> bool:
        """
        Comprehensive validation for supplementary data.

        Args:
            df: Supplementary DataFrame to validate

        Returns:
            bool: True if all validations pass
        """
        print("\nValidating Supplementary Data...")
        self.reset()

        all_passed = True

        # Check key columns exist
        key_cols = ['game_id', 'play_id', 'pass_result']
        missing = set(key_cols) - set(df.columns)
        if missing:
            self._add_error(f"Supplementary Data: Missing key columns: {missing}")
            all_passed = False

        # Check for nulls in critical columns
        if all_passed:
            critical_cols = ['game_id', 'play_id']
            all_passed &= self.validate_no_nulls(df, critical_cols, "Supplementary Data")

        # Check categorical values
        if 'pass_result' in df.columns:
            all_passed &= self.validate_categorical_values(
                df, 'pass_result', self.VALID_PASS_RESULTS, "Supplementary Data"
            )

        if 'team_coverage_man_zone' in df.columns:
            # Allow null values for coverage type (some plays have unknown coverage)
            all_passed &= self.validate_categorical_values(
                df, 'team_coverage_man_zone', self.VALID_COVERAGE_TYPES,
                "Supplementary Data", allow_null=True
            )
            # Report null count for informational purposes
            null_count = df['team_coverage_man_zone'].isnull().sum()
            if null_count > 0:
                print(f"  ⚠️ Note: {null_count} plays ({null_count/len(df)*100:.2f}%) have unknown coverage type")

        # Check for duplicates
        dup_count = df.duplicated(subset=['game_id', 'play_id']).sum()
        if dup_count > 0:
            self._add_error(f"Supplementary Data: Found {dup_count:,} duplicate plays")
            all_passed = False

        if all_passed:
            print("✅ Supplementary data validation passed")
        else:
            print("❌ Supplementary data validation completed with issues")

        return all_passed

    def validate_merge_compatibility(
        self,
        df_input: pd.DataFrame,
        df_output: pd.DataFrame,
        df_supp: pd.DataFrame
    ) -> bool:
        """
        Validate that datasets can be properly merged.

        Args:
            df_input: Input DataFrame
            df_output: Output DataFrame
            df_supp: Supplementary DataFrame

        Returns:
            bool: True if merge compatibility checks pass
        """
        print("\nValidating Merge Compatibility...")
        self.reset()

        all_passed = True

        # Check input-output compatibility
        input_plays = set(df_input[['game_id', 'play_id']].drop_duplicates().itertuples(index=False, name=None))
        output_plays = set(df_output[['game_id', 'play_id']].drop_duplicates().itertuples(index=False, name=None))

        missing_in_output = input_plays - output_plays
        extra_in_output = output_plays - input_plays

        if missing_in_output:
            self._add_warning(f"{len(missing_in_output):,} plays in input missing from output")

        if extra_in_output:
            self._add_warning(f"{len(extra_in_output):,} plays in output not in input")

        # Check supplementary compatibility
        supp_plays = set(df_supp[['game_id', 'play_id']].drop_duplicates().itertuples(index=False, name=None))

        missing_supp = input_plays - supp_plays
        if missing_supp:
            self._add_warning(f"{len(missing_supp):,} plays in input missing from supplementary")
            all_passed = False

        if all_passed:
            print("✅ Merge compatibility validation passed")
        else:
            print("❌ Merge compatibility validation completed with issues")

        return all_passed

    def get_validation_summary(self) -> Dict[str, List[str]]:
        """
        Get summary of all validation errors and warnings.

        Returns:
            Dict with 'errors' and 'warnings' keys
        """
        return {
            'errors': self.errors,
            'warnings': self.warnings
        }
