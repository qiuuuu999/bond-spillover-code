# Corporate bond lead-lag spillovers

Code for three things, on monthly U.S. corporate bond returns:

1. Replication of Daria's lead-lag strategy (D-Total / Own / Cross on 30 yield portfolios).
2. Avramov's spillover strategies (Pi, Omega, Omega_offd, Omega_d, 0-U, 0-L).
3. A benchmark comparison table: zero forecast, rating moving average, Daria (original
   and fixed timing) and Avramov Pi, all scored on 2012-09 to 2023-12 with the same
   long/short rule and the same measures.

## Files
- `src/common.py`: paths and plotting helpers
- `src/leadlag.py`: portfolios, lead-lag matrix, strategies, statistics
- `src/step0_load_data.py`: reads the raw CSV, saves a parquet copy
- `src/phase2_daria.py`: Daria replication
- `src/phase3_avramov.py`: Avramov spillover
- `src/benchmark_table.py`: benchmark comparison table
- `tests/test_leadlag.py`: unit tests

## Data
Not included. Put `bond_returns.csv` in `data/raw/`. Ask Austin for the Drive link.

```
mkdir -p data/raw data/processed results/tables results/figures
```

## Run
From the repo root:

```
pip install -r requirements.txt
python src/step0_load_data.py      # once: data/raw/bond_returns.csv -> data/processed/bond_returns.parquet
python src/phase2_daria.py         # Daria replication -> results/
python src/phase3_avramov.py       # Avramov spillover -> results/
python src/benchmark_table.py      # prints the benchmark table
python -c "import sys; sys.path.insert(0, 'src'); import benchmark_table as b; print(b.write_outputs(b.build()))"
                                   # writes results/tables/benchmark_*.csv and benchmark_table.tex
pytest tests/
```
