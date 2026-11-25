# Replication tables

R2_oos in %, vs. the historical-mean (EH) benchmark. In parentheses: the paper's value.
OOS origins 1989:01-2017:12 (returns realised 1990:01-2018:12).

## Table1 - paper convention (authors' design, replication)

| Model | 2y | 3y | 4y | 5y | 7y | 10y | EW | CW p (EW) |
|---|---|---|---|---|---|---|---|---|
| PCA (10 components) | -51.2 (-53.0) | -36.9 (-36.2) | -28.8 (-27.5) | -22.9 (-20.3) | -16.0 (-12.4) | -5.2 (-0.7) | -21.0 (-17.7) | 0.117 |
| PCA (5 components) | -52.7 (-54.9) | -39.0 (-38.8) | -31.9 (-30.4) | -24.8 (-20.3) | -20.1 (-15.3) | -8.7 (-3.1) | -24.4 (-20.0) | 0.104 |
| PCA (3 components) | -20.3 (-17.6) | -13.3 (-10.2) | -8.7 (-5.3) | -3.2 (1.0) | 0.2 (2.9) | 7.4 (10.2) | -2.4 (1.0) | 0.035 |
| PCA-squared (5 components) | -52.0 (-55.0) | -39.8 (-42.1) | -30.5 (-32.5) | -23.2 (-22.6) | -17.5 (-16.4) | -8.3 (-5.5) | -23.2 (-22.4) | 0.063 |
| PCA-squared (3 components) | -43.1 (-46.8) | -34.5 (-38.8) | -25.7 (-30.6) | -18.5 (-21.0) | -13.2 (-17.0) | -5.7 (-8.9) | -18.7 (-22.5) | 0.062 |
| Partial least squares (5 components) | -51.8 (-56.3) | -36.8 (-40.5) | -29.1 (-33.4) | -22.9 (-25.7) | -14.3 (-18.6) | -3.0 (-9.5) | -19.8 (-24.8) | 0.096 |
| Partial least squares (3 components) | -52.0 (-57.9) | -38.5 (-40.7) | -31.3 (-31.9) | -24.6 (-22.9) | -18.1 (-14.6) | -6.4 (-1.8) | -22.7 (-20.2) | 0.093 |
| Ridge | -35.9 (-40.1) | -23.3 (-25.8) | -16.6 (-18.9) | -11.7 (-11.4) | -6.6 (-6.0) | 5.0 (4.6) | -9.3 (-9.9) | 0.056 |
| Lasso | -9.9 (-11.5) | -4.5 (-8.1) | -1.6 (-2.5) | 0.8 (0.2) | 3.1 (2.3) | 10.5 (9.3) | 3.6 (2.3) | 0.023 |
| Elastic net | -10.0 (-10.7) | -4.7 (-8.4) | -1.3 (-5.1) | 1.0 (0.4) | 2.8 (0.3) | 10.2 (7.0) | 3.4 (0.7) | 0.024 |
| Gradient boosted tree | -11.4 (4.9) | -7.4 (4.9) | -8.1 (7.0) | -6.5 (10.8) | -6.5 (7.1) | 1.1 (11.2) | -4.2 (8.9) | 0.604 |
| Random forest | 15.0 (12.2) | 17.1 (13.1) | 19.0 (15.2) | 21.0 (17.4) | 21.9 (14.9) | 24.7 (16.0) | 20.7 (15.9) | 0.000 |
| Extreme tree | 20.5 (3.9) | 24.1 (10.1) | 26.4 (14.3) | 28.4 (16.9) | 29.2 (19.7) | 32.3 (24.6) | 28.4 (17.9) | 0.000 |
| NN - 1 layer (3 nodes) | 6.0 (12.7) | 10.0 (16.4) | 13.2 (19.5) | 15.3 (21.6) | 18.6 (23.1) | 21.9 (26.4) | 17.4 (23.0) | 0.003 |
| NN - 1 layer (5 nodes) | 1.9 (7.0) | 3.4 (10.7) | 7.6 (14.6) | 10.4 (17.2) | 13.9 (18.9) | 17.2 (22.9) | 12.1 (18.2) | 0.005 |
| NN - 1 layer (7 nodes) | 1.9 (-3.2) | 5.7 (3.0) | 8.0 (7.1) | 11.2 (12.1) | 13.6 (13.6) | 17.3 (17.1) | 12.4 (11.5) | 0.006 |
| NN - 2 layer (3 nodes each) | 3.7 (7.4) | 9.7 (10.8) | 13.2 (12.9) | 16.3 (14.7) | 18.8 (16.3) | 22.1 (19.3) | 18.1 (16.4) | 0.003 |
| NN - 2 layer (5 nodes each) | 6.6 (8.9) | 11.3 (13.0) | 15.2 (16.0) | 18.5 (18.5) | 21.1 (20.4) | 25.1 (23.6) | 20.4 (20.2) | 0.004 |
| NN - 2 layer (7 nodes each) | 3.6 (9.0) | 9.1 (15.2) | 13.0 (18.1) | 16.7 (21.2) | 19.7 (23.7) | 24.3 (27.4) | 18.6 (23.1) | 0.003 |
| NN - 3 layer (3 nodes each) | 3.7 (3.4) | 9.5 (8.9) | 13.1 (10.9) | 15.6 (11.2) | 18.1 (12.7) | 21.0 (15.1) | 17.5 (12.9) | 0.007 |
| NN - 3 layer (5 nodes each) | 5.5 (3.6) | 11.0 (7.4) | 15.0 (8.9) | 17.8 (10.6) | 20.5 (11.6) | 23.6 (13.7) | 19.8 (11.7) | 0.005 |
| NN - 3 layer (7 nodes each) | 4.1 (3.9) | 12.3 (6.7) | 16.2 (8.3) | 19.5 (8.9) | 22.0 (11.1) | 25.5 (13.2) | 21.3 (10.8) | 0.004 |
| NN - 3 layer (5,4,3 nodes each) | 4.4 (-0.9) | 11.5 (2.8) | 15.1 (5.6) | 17.7 (6.5) | 19.5 (8.3) | 21.9 (10.6) | 19.0 (8.0) | 0.006 |
| NN - 1 layer (7 nodes), lagged inputs: t-1:t-11 | 12.1 (6.4) | 13.9 (14.4) | 15.5 (17.0) | 14.9 (19.5) | 15.8 (20.3) | 14.8 (24.4) | 15.4 (20.6) | 0.013 |

Mean absolute gap vs. paper: 4.6 pp (median 3.8 pp) over 168 cells.

## Table1 - strict real-time convention (no unrealised targets)

| Model | 2y | 3y | 4y | 5y | 7y | 10y | EW | CW p (EW) |
|---|---|---|---|---|---|---|---|---|
| PCA (10 components) | -90.7 | -71.7 | -61.0 | -53.0 | -41.8 | -26.3 | -49.1 | 0.436 |
| PCA (5 components) | -76.7 | -60.6 | -52.0 | -43.4 | -37.1 | -22.2 | -42.2 | 0.240 |
| PCA (3 components) | -33.3 | -25.3 | -19.6 | -12.9 | -8.6 | -0.1 | -11.9 | 0.077 |
| PCA-squared (5 components) | -102.7 | -88.7 | -75.4 | -64.4 | -53.7 | -38.5 | -62.5 | 0.289 |
| PCA-squared (3 components) | -84.1 | -73.5 | -61.0 | -50.6 | -41.9 | -31.0 | -50.0 | 0.216 |
| Partial least squares (5 components) | -85.5 | -67.7 | -57.7 | -49.0 | -37.3 | -23.1 | -45.2 | 0.337 |
| Partial least squares (3 components) | -78.3 | -62.5 | -53.8 | -46.0 | -37.1 | -22.1 | -43.0 | 0.251 |
| Ridge | -61.5 | -44.6 | -36.4 | -29.4 | -22.0 | -8.6 | -26.7 | 0.191 |
| Lasso | -9.0 | -5.4 | -5.6 | -13.3 | -16.0 | -9.2 | -10.5 | 0.488 |
| Elastic net | -8.9 | -5.8 | -8.8 | -14.1 | -15.8 | -9.7 | -11.2 | 0.511 |
| Gradient boosted tree | -14.5 | -14.8 | -14.1 | -12.7 | -13.0 | -11.0 | -13.7 | 0.963 |
| Random forest | -80.1 | -84.1 | -84.5 | -81.5 | -78.1 | -66.6 | -80.8 | 0.880 |
| Extreme tree | -69.6 | -70.8 | -69.8 | -65.8 | -63.1 | -52.0 | -65.4 | 0.861 |
| NN - 1 layer (3 nodes) | -36.3 | -27.9 | -25.4 | -20.8 | -16.9 | -10.0 | -20.3 | 0.560 |
| NN - 1 layer (5 nodes) | -38.0 | -30.5 | -26.5 | -21.0 | -16.4 | -8.4 | -20.1 | 0.535 |
| NN - 1 layer (7 nodes) | -28.3 | -25.4 | -20.8 | -16.3 | -12.3 | -5.9 | -15.5 | 0.348 |
| NN - 2 layer (3 nodes each) | -25.8 | -18.1 | -12.3 | -7.4 | -3.2 | 3.4 | -6.0 | 0.232 |
| NN - 2 layer (5 nodes each) | -28.6 | -22.1 | -16.8 | -12.7 | -8.6 | -1.5 | -11.4 | 0.333 |
| NN - 2 layer (7 nodes each) | -20.8 | -15.9 | -12.4 | -8.3 | -3.8 | 1.9 | -6.8 | 0.247 |
| NN - 3 layer (3 nodes each) | -24.3 | -17.1 | -13.0 | -8.8 | -4.8 | 1.2 | -7.3 | 0.351 |
| NN - 3 layer (5 nodes each) | -23.0 | -17.5 | -14.5 | -9.4 | -6.3 | -0.6 | -8.7 | 0.365 |
| NN - 3 layer (7 nodes each) | -25.1 | -16.6 | -12.2 | -7.5 | -2.7 | 3.6 | -5.7 | 0.225 |
| NN - 3 layer (5,4,3 nodes each) | -27.3 | -18.5 | -14.8 | -10.3 | -7.0 | -1.3 | -9.5 | 0.395 |
| NN - 1 layer (7 nodes), lagged inputs: t-1:t-11 | -43.8 | -44.7 | -46.4 | -46.6 | -45.3 | -42.5 | -47.8 | 0.310 |

## Table1 - effect of removing look-ahead (EW R2_oos)

Decomposition: paper -> realised (train only on targets realised by t) -> strict (+ 11-month train/validation embargo).

| Model | Paper | Realised | Strict | Look-ahead effect | Embargo effect | Total |
|---|---|---|---|---|---|---|
| PCA (10 components) | -21.0 | -49.1 | -49.1 | -28.1 | +0.0 | -28.1 |
| PCA (5 components) | -24.4 | -42.2 | -42.2 | -17.9 | +0.0 | -17.9 |
| PCA (3 components) | -2.4 | -11.9 | -11.9 | -9.5 | +0.0 | -9.5 |
| PCA-squared (5 components) | -23.2 | -62.5 | -62.5 | -39.4 | +0.0 | -39.4 |
| PCA-squared (3 components) | -18.7 | -50.0 | -50.0 | -31.4 | +0.0 | -31.4 |
| Partial least squares (5 components) | -19.8 | -45.2 | -45.2 | -25.4 | +0.0 | -25.4 |
| Partial least squares (3 components) | -22.7 | -43.0 | -43.0 | -20.3 | +0.0 | -20.3 |
| Ridge | -9.3 | -27.0 | -26.7 | -17.7 | +0.4 | -17.3 |
| Lasso | 3.6 | -19.1 | -10.5 | -22.7 | +8.6 | -14.1 |
| Elastic net | 3.4 | -19.1 | -11.2 | -22.5 | +7.9 | -14.6 |
| Gradient boosted tree | -4.2 | n/a | -13.7 | n/a | n/a | -9.5 |
| Random forest | 20.7 | -80.8 | -80.8 | -101.6 | +0.0 | -101.6 |
| Extreme tree | 28.4 | -65.4 | -65.4 | -93.8 | +0.0 | -93.8 |
| NN - 1 layer (3 nodes) | 17.4 | -6.6 | -20.3 | -24.0 | -13.7 | -37.7 |
| NN - 1 layer (5 nodes) | 12.1 | n/a | -20.1 | n/a | n/a | -32.2 |
| NN - 1 layer (7 nodes) | 12.4 | n/a | -15.5 | n/a | n/a | -27.9 |
| NN - 2 layer (3 nodes each) | 18.1 | n/a | -6.0 | n/a | n/a | -24.2 |
| NN - 2 layer (5 nodes each) | 20.4 | n/a | -11.4 | n/a | n/a | -31.8 |
| NN - 2 layer (7 nodes each) | 18.6 | n/a | -6.8 | n/a | n/a | -25.4 |
| NN - 3 layer (3 nodes each) | 17.5 | n/a | -7.3 | n/a | n/a | -24.8 |
| NN - 3 layer (5 nodes each) | 19.8 | n/a | -8.7 | n/a | n/a | -28.5 |
| NN - 3 layer (7 nodes each) | 21.3 | n/a | -5.7 | n/a | n/a | -27.0 |
| NN - 3 layer (5,4,3 nodes each) | 19.0 | n/a | -9.5 | n/a | n/a | -28.5 |
| NN - 1 layer (7 nodes), lagged inputs: t-1:t-11 | 15.4 | n/a | -47.8 | n/a | n/a | -63.2 |

## Table2 - paper convention (authors' design, replication)

| Model | 2y | 3y | 4y | 5y | 7y | 10y | EW | CW p (EW) |
|---|---|---|---|---|---|---|---|---|
| PCA - first 8 PC'S | -5.2 (-9.8) | 0.6 (-2.9) | 3.1 (0.3) | 5.5 (3.0) | 6.4 (3.3) | 7.1 (4.5) | 4.9 (1.8) | 0.001 |
| PCA as in Ludvigson and Ng (2009) | 2.0 (-3.4) | 4.7 (0.2) | 6.4 (1.6) | 6.2 (1.6) | 2.4 (-1.4) | -2.1 (-4.7) | 2.9 (-1.3) | 0.004 |
| PLS - 8 components | -69.2 (-40.7) | -45.6 (-19.7) | -34.2 (-12.0) | -27.5 (-8.2) | -18.5 (-2.7) | -10.6 (3.4) | -25.8 (-6.4) | 0.001 |
| Ridge (using CP factor) | -37.7 (-45.3) | -18.2 (-23.6) | -7.3 (-16.7) | -2.8 (-13.2) | 3.1 (-3.1) | 5.0 (5.3) | -1.1 (-5.6) | 0.000 |
| Lasso (using CP factor) | 3.3 (6.4) | 7.5 (11.2) | 11.3 (12.9) | 14.6 (14.4) | 22.7 (19.6) | 24.9 (23.7) | 21.6 (21.0) | 0.001 |
| Elastic net (using CP factor) | 3.2 (6.4) | 7.6 (11.0) | 12.1 (14.3) | 15.8 (15.7) | 22.6 (21.7) | 26.9 (29.1) | 22.4 (22.0) | 0.001 |
| Ridge (using fwd rates directly) | -46.0 (-52.2) | -30.8 (-28.7) | -23.9 (-22.7) | -18.7 (-18.3) | -10.6 (-13.1) | -7.5 (-3.5) | -16.3 (-15.4) | 0.000 |
| Lasso (using fwd rates directly) | 12.3 (11.0) | 15.1 (12.0) | 15.2 (12.3) | 16.1 (16.4) | 16.7 (19.9) | 21.2 (23.6) | 19.7 (20.7) | 0.002 |
| Elastic net (using fwd rates directly) | 12.6 (10.2) | 15.1 (14.2) | 15.9 (16.0) | 14.9 (13.2) | 17.5 (19.9) | 21.5 (23.6) | 19.9 (21.0) | 0.002 |
| Gradient boosted tree | 3.5 (13.1) | 4.1 (15.9) | 4.2 (18.1) | 7.8 (23.8) | 9.4 (22.5) | 19.5 (25.5) | 11.7 (26.2) | 0.003 |
| Random forest | 34.0 (26.7) | 37.0 (21.5) | 40.2 (22.0) | 42.6 (24.4) | 43.8 (20.0) | 44.3 (25.0) | 43.4 (26.6) | 0.000 |
| Extreme tree | 47.6 (23.0) | 49.7 (23.4) | 52.1 (22.3) | 54.1 (23.7) | 55.5 (29.9) | 56.9 (29.6) | 55.3 (29.2) | 0.000 |
| NN 1 layer (32 nodes), fwd rates direct | 20.7 (6.0) | 27.0 (13.6) | 30.7 (17.8) | 31.9 (22.0) | 33.0 (22.5) | 35.0 (26.5) | 33.6 (22.4) | 0.000 |
| NN 2 layer (32, 16 nodes), fwd rates direct | 24.7 (16.6) | 30.5 (21.5) | 33.5 (24.9) | 35.3 (28.0) | 35.6 (29.4) | 36.8 (32.3) | 36.5 (29.3) | 0.000 |
| NN 3 layer (32, 16, 8 nodes), fwd rates direct | 25.3 (24.8) | 30.1 (26.3) | 32.6 (29.7) | 34.8 (32.0) | 34.8 (31.7) | 35.3 (33.7) | 35.4 (32.5) | 0.000 |
| NN 1 layer (32 nodes), fwd rates net (1 layer: 3 nodes) | 4.3 (8.4) | 16.5 (19.0) | 22.6 (23.8) | 27.0 (25.6) | 29.6 (27.2) | 34.0 (29.5) | 29.1 (27.2) | 0.000 |
| NN 2 layer (32,16, nodes), fwd rates net (1 layer: 3 nodes) | 13.9 (12.1) | 24.8 (15.7) | 30.4 (20.0) | 33.5 (23.5) | 34.7 (25.4) | 36.7 (28.1) | 34.8 (25.1) | 0.000 |
| NN 3 layer (32,16, 8 nodes), fwd rates net (1 layer: 3 nodes) | 14.1 (7.6) | 24.0 (16.3) | 30.8 (20.2) | 34.7 (23.7) | 36.3 (25.0) | 38.9 (28.1) | 36.2 (25.0) | 0.000 |
| NN 1 layer group ensem (1 node per group), fwd rates direct | 23.8 (12.6) | 28.9 (17.3) | 31.2 (21.6) | 32.5 (24.2) | 31.3 (25.9) | 31.3 (29.6) | 32.3 (25.9) | 0.000 |
| NN 1 layer group ensem (1 node per group), fwd rates net (1 layer: 3 nodes) | 22.2 (20.0) | 29.1 (25.6) | 33.4 (29.5) | 35.7 (31.2) | 37.0 (33.6) | 39.4 (36.3) | 37.6 (34.0) | 0.000 |
| NN 2 layer group ensem (2,1 nodes per group / hidden layer), fwd rates net (2 layer: 3 nodes) | 16.9 (17.3) | 25.3 (23.6) | 29.9 (27.8) | 32.6 (29.8) | 34.3 (31.0) | 37.3 (33.0) | 34.7 (31.6) | 0.000 |
| NN 3 layer group ensem (3, 2, 1 nodes per group / hidden layer), fwd rates net (3 layer: 3 nodes) | 15.1 (13.6) | 23.8 (20.0) | 27.6 (23.7) | 30.2 (26.1) | 31.1 (27.5) | 33.7 (30.7) | 31.8 (27.9) | 0.000 |

Mean absolute gap vs. paper: 7.3 pp (median 4.1 pp) over 154 cells.

## Table2 - strict real-time convention (no unrealised targets)

| Model | 2y | 3y | 4y | 5y | 7y | 10y | EW | CW p (EW) |
|---|---|---|---|---|---|---|---|---|
| PCA - first 8 PC'S | -27.0 | -19.6 | -17.5 | -15.0 | -15.6 | -17.5 | -17.4 | 0.018 |
| PCA as in Ludvigson and Ng (2009) | -13.6 | -13.3 | -14.1 | -15.4 | -22.3 | -30.4 | -21.4 | 0.045 |
| PLS - 8 components | -169.7 | -121.0 | -99.4 | -83.9 | -64.8 | -48.7 | -79.4 | 0.009 |
| Ridge (using CP factor) | -134.1 | -87.3 | -66.4 | -55.8 | -41.1 | -29.5 | -47.3 | 0.002 |
| Lasso (using CP factor) | -33.8 | -20.4 | -18.0 | -16.0 | -16.4 | -3.3 | -8.9 | 0.034 |
| Elastic net (using CP factor) | -33.6 | -20.3 | -18.1 | -15.5 | -15.9 | -2.0 | -8.2 | 0.029 |
| Ridge (using fwd rates directly) | -139.8 | -110.7 | -97.8 | -87.1 | -65.6 | -50.0 | -74.4 | 0.005 |
| Lasso (using fwd rates directly) | -16.1 | -8.8 | -9.4 | -8.9 | -3.7 | 3.6 | -2.4 | 0.015 |
| Elastic net (using fwd rates directly) | -16.1 | -8.9 | -6.4 | -8.0 | -5.0 | 3.5 | -1.8 | 0.013 |
| Gradient boosted tree | -30.6 | -27.5 | -21.9 | -14.2 | -11.1 | -3.5 | -11.9 | 0.473 |
| Random forest | -30.3 | -29.7 | -27.5 | -23.8 | -22.3 | -18.7 | -24.8 | 0.297 |
| Extreme tree | -25.4 | -26.0 | -24.1 | -20.0 | -16.6 | -10.3 | -19.0 | 0.226 |
| NN 3 layer (32, 16, 8 nodes), fwd rates direct | -21.9 | -12.3 | -9.5 | -4.4 | -5.4 | -2.2 | -7.0 | 0.001 |
| NN 1 layer group ensem (1 node per group), fwd rates net (1 layer: 3 nodes) | -20.8 | -10.5 | -5.0 | -1.3 | 3.6 | 11.2 | 1.5 | 0.027 |

_Not yet computed: m_nn1_direct, m_nn2_direct, m_nn1_fwdnet, m_nn2_fwdnet, m_nn3_fwdnet, m_grp1_direct, m_grp2_fwdnet, m_grp3_fwdnet_

## Table2 - effect of removing look-ahead (EW R2_oos)

Decomposition: paper -> realised (train only on targets realised by t) -> strict (+ 11-month train/validation embargo).

| Model | Paper | Realised | Strict | Look-ahead effect | Embargo effect | Total |
|---|---|---|---|---|---|---|
| PCA - first 8 PC'S | 4.9 | n/a | -17.4 | n/a | n/a | -22.3 |
| PCA as in Ludvigson and Ng (2009) | 2.9 | n/a | -21.4 | n/a | n/a | -24.2 |
| PLS - 8 components | -25.8 | n/a | -79.4 | n/a | n/a | -53.6 |
| Ridge (using CP factor) | -1.1 | n/a | -47.3 | n/a | n/a | -46.2 |
| Lasso (using CP factor) | 21.6 | n/a | -8.9 | n/a | n/a | -30.5 |
| Elastic net (using CP factor) | 22.4 | n/a | -8.2 | n/a | n/a | -30.6 |
| Ridge (using fwd rates directly) | -16.3 | n/a | -74.4 | n/a | n/a | -58.1 |
| Lasso (using fwd rates directly) | 19.7 | n/a | -2.4 | n/a | n/a | -22.1 |
| Elastic net (using fwd rates directly) | 19.9 | n/a | -1.8 | n/a | n/a | -21.7 |
| Gradient boosted tree | 11.7 | n/a | -11.9 | n/a | n/a | -23.6 |
| Random forest | 43.4 | n/a | -24.8 | n/a | n/a | -68.2 |
| Extreme tree | 55.3 | -19.0 | -19.0 | -74.4 | +0.0 | -74.4 |
| NN 3 layer (32, 16, 8 nodes), fwd rates direct | 35.4 | n/a | -7.0 | n/a | n/a | -42.4 |
| NN 1 layer group ensem (1 node per group), fwd rates net (1 layer: 3 nodes) | 37.6 | -9.8 | 1.5 | -47.4 | +11.2 | -36.2 |
