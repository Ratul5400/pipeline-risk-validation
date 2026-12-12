# Data

`synthetic_network.csv` is written by `examples/run_example.py` from the
network that `riskval.sample.synthetic_network` builds from a fixed random
seed. It describes no real pipeline, operator or leak history.

The generator makes leaks depend on a geohazard factor that only the
"augmented" score can see, so that score outperforms the baseline by
construction. Results computed from this file are a demonstration of the
calculations and must not be cited as findings.

Do not add operator data or leak records to this folder.
