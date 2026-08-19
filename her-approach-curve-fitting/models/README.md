``her_it_surrogate.pth`` is the v4 Tanh network trained with
``kto <= 10`` and ``dis_z >= 0.01``.

``scripts/02_train_surrogate.py`` overwrites this file and also writes
``her_it_surrogate_bundle.pt`` (weights + feature scalers).
