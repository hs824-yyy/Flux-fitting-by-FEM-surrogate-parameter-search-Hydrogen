Place experimental files here.

Included
--------
- ``ExperimentalDataHER.csv`` : example SECM approach curve with columns
  ``Position (um)``, ``Tip Current (pA)``.

Optional Excel names used by the MATLAB COMSOL fitter
-----------------------------------------------------
- ``HERrawdata.xlsx``
- ``HERrawdata_lowess_smoothed.xlsx``
- ``HERrawdata_adaptive_sampling.xlsx``

The Python path can also consume those Excel files (paired x,y columns) via
``scripts/01_preprocess_experiment.py --input ...``.
