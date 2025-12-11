# NFL Defender Analysis

## Overview

Analysis of NFL defensive coverage patterns and defender convergence behavior using Next Gen Stats tracking data. This project examines spatial positioning of defensive players relative to ball location across different coverage schemes, play outcomes, and pass distances.

Dataset Source: [NFL Big Data Bowl 2026 - Analytics on Kaggle](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-analytics)

## Usage

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Configure analysis parameters in `src/config.py` (weeks to process, preprocessing options, etc.)

3. Run notebooks in sequence:
   - `01_data_exploration.ipynb` - Initial data exploration
   - `02_preprocessing.ipynb` - Data cleaning and feature engineering
   - `03_data_aggregation.ipynb` - Spatial aggregation and binning
   - `04_convergence_visualization.ipynb` - Convergence pattern visualization
   - `05_player_analysis_visualization.ipynb` - Player-level analysis

## Project Structure

```
nfl-defender-analysis/
├── src/                          # Python source modules
│   ├── config.py                 # Configuration parameters
│   ├── data_loader.py            # Data loading utilities
│   ├── data_validator.py         # Data validation
│   ├── feature_engineering.py    # Feature creation
│   ├── aggregation.py            # Spatial aggregation
│   ├── convergence_analysis.py   # Convergence metrics
│   └── utils.py                  # Helper functions
├── notebooks/                    # Jupyter notebooks (run in order)
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_data_aggregation.ipynb
│   ├── 04_convergence_visualization.ipynb
│   └── 05_player_analysis_visualization.ipynb
├── scripts/                      # Batch processing scripts
├── data/                         # Raw NFL tracking data
├── cache/                        # Cached preprocessed data
├── outputs/                      # Generated visualizations
└── reports/                      # Project reports
```