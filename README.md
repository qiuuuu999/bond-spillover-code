# Corporate bond lead-lag spillovers

Code for the lead-lag / spillover analysis on monthly U.S. corporate bond returns.

## Layout
- src/leadlag.py: yield portfolios, lead-lag matrix, Total / Own / Cross and Avramov strategies, costs
- src/phase*.py: benchmark checks, including the Daria reproduction, robustness grid, statistics, costs and baselines
- src/step3, src/step4: other ways to build the signal, chosen on 2007-2018 and tested on 2019+
- tests/: unit tests

## Data
Not included. Put bond_returns.csv and factor_model.csv in data/raw/. Ask Austin for the Drive link.
Scripts write their outputs to results/.
