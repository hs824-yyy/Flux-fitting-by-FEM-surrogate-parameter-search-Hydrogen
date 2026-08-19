COMSOL-generated surrogate training tables.

- ``dataset_HER_iT_disz_kto_ktr_kso_ksr_f_Ra_v4.csv`` : table used to train the bundled weights
- ``dataset_HER_iT_disz_kto_ktr_kso_ksr_f_Ra_v5.csv`` : later Sobol sweep (resume-capable generator)
- ``dataset_HER_sample.csv`` : first 200 rows of v5, for a quick training smoke test

Columns: ``dis_z, kto, ktr, kso, ksr, f, Ra, i_T``

Regenerate with ``matlab/generate_comsol_dataset.m``.
