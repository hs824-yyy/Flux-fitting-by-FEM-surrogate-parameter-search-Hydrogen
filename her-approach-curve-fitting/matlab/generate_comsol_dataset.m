%% Generate HER COMSOL dataset for the surrogate model
% Random samples of [dis_z, kto, ktr, kso, ksr, f, Ra] -> i_T
%
% Requirements: COMSOL LiveLink for MATLAB
% Place the MPH model under ../comsol_models/ or edit source_mph below.
clear; clc;

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(this_dir);

source_mph = fullfile(root_dir, 'comsol_models', 'ApproachingCurve2D_HER_fitting_20251203.mph');
work_mph   = fullfile(root_dir, 'comsol_models', 'ApproachingCurve2D_HER_dataset_generation_work.mph');
out_csv    = fullfile(root_dir, 'data', 'comsol', 'dataset_HER_iT_disz_kto_ktr_kso_ksr_f_Ra_v5.csv');

model = mphload(source_mph);

disp('Cleaning previous solutions...')
all_solutions = cell(model.sol.tags());
for i = 1:numel(all_solutions)
    sol_tag = all_solutions{i};
    if ~strcmp(sol_tag, 'sol1')
        model.sol.remove(sol_tag);
    else
        model.sol('sol1').clearSolution();
    end
end

mphsave(model, work_mph);
fprintf('Saved working COMSOL model as %s\n', work_mph);

pname.dis_z = 'dis_z';
pname.kto   = 'kto';
pname.ktr   = 'ktr';
pname.kso   = 'kso';
pname.ksr   = 'ksr';
pname.f     = 'f';
pname.Ra    = 'Ra';

use_global_eval = false;
it_varname = 'i_T';
integ_expr = '2*pi*root.r*tds.ntflux_cH2*96485*2[A*s/mol]';
integ_geom = 'line';
integ_selection = 3;
integ_unit = 'pA';

use_parametric_sweep_for_disz = true;
study_tag = 'std1';
param_sweep_tag = 'param2';

N_total    = 100000;
save_every = 200;

disz_range = [0.01, 0.46];      % um
kto_range  = [0.1, 15];         % cm/s
ktr_range  = [0, 0.1];          % cm/s
kso_range  = [0, 0.1];
ksr_range  = [0, 0.1];
f_range    = [500, 25000];      % nmol/(cm^2*s)
Ra_range   = [10, 60];          % nm

alpha_z = 1;
beta_z  = 1;
ksr_zero_fraction = 0.10;
alpha_ksr = 0.45;
beta_ksr  = 2.0;

rng(20260430);

try
    p = sobolset(7, 'Skip', 1e3, 'Leap', 1e2);
    p = scramble(p, 'MatousekAffineOwen');
    U = net(p, N_total);
catch
    U = rand(N_total, 7);
end

map_lin = @(u, lo, hi) lo + (hi - lo) .* u;
map_log = @(u, lo, hi) exp(log(lo) + log(hi / lo) .* u);

u_disz = betainv(U(:,1), alpha_z, beta_z);
disz_samples = map_lin(u_disz, disz_range(1), disz_range(2));
kto_samples = map_lin(U(:,2), kto_range(1), kto_range(2));

u_ktr_raw = U(:,3);
ktr_samples = zeros(N_total, 1);
nonzero_ktr = u_ktr_raw > ksr_zero_fraction;
u_ktr_beta = (u_ktr_raw(nonzero_ktr) - ksr_zero_fraction) ./ (1 - ksr_zero_fraction);
ktr_samples(nonzero_ktr) = ktr_range(2) .* betainv(u_ktr_beta, alpha_ksr, beta_ksr);

u_kso_raw = U(:,4);
kso_samples = zeros(N_total, 1);
nonzero_kso = u_kso_raw > ksr_zero_fraction;
u_kso_beta = (u_kso_raw(nonzero_kso) - ksr_zero_fraction) ./ (1 - ksr_zero_fraction);
kso_samples(nonzero_kso) = kso_range(2) .* betainv(u_kso_beta, alpha_ksr, beta_ksr);

u_ksr_raw = U(:,5);
ksr_samples = zeros(N_total, 1);
nonzero_ksr = u_ksr_raw > ksr_zero_fraction;
u_ksr_beta = (u_ksr_raw(nonzero_ksr) - ksr_zero_fraction) ./ (1 - ksr_zero_fraction);
ksr_samples(nonzero_ksr) = ksr_range(2) .* betainv(u_ksr_beta, alpha_ksr, beta_ksr);

f_samples  = map_log(U(:,6), f_range(1), f_range(2));
Ra_samples = map_lin(U(:,7), Ra_range(1), Ra_range(2));

done = 0;
if isfile(out_csv)
    T_old = readtable(out_csv);
    done = height(T_old);
    fprintf('Detected existing dataset with %d rows, resuming...\n', done);
end

for idx = (done + 1):N_total
    dis_z = disz_samples(idx);
    kto   = kto_samples(idx);
    ktr   = ktr_samples(idx);
    kso   = kso_samples(idx);
    ksr   = ksr_samples(idx);
    f     = f_samples(idx);
    Ra    = Ra_samples(idx);
    i_T = NaN;

    try
        model.param.set(pname.dis_z, sprintf('%.15g[um]', dis_z));
        model.param.set(pname.kto,   sprintf('%.15g[cm/s]', kto));
        model.param.set(pname.ktr,   sprintf('%.15g[cm/s]', ktr));
        model.param.set(pname.kso,   sprintf('%.15g[cm/s]', kso));
        model.param.set(pname.ksr,   sprintf('%.15g[cm/s]', ksr));
        model.param.set(pname.f,     sprintf('%.15g[nmol/(cm^2*s)]', f));
        model.param.set(pname.Ra,    sprintf('%.15g[nm]', Ra));
        if use_parametric_sweep_for_disz
            model.study(study_tag).feature(param_sweep_tag).set('plistarr', sprintf('%.15g', dis_z));
        end

        mphrun(model);

        if use_global_eval
            i_T = mphglobal(model, it_varname);
        else
            i_T = mphint2(model, integ_expr, integ_geom, ...
                'selection', integ_selection, 'unit', integ_unit);
        end
        if ~isscalar(i_T)
            i_T = i_T(end);
        end
    catch ME
        warning('Sample #%d failed: %s', idx, ME.message);
    end

    Trow = table(dis_z, kto, ktr, kso, ksr, f, Ra, i_T, ...
        'VariableNames', {'dis_z','kto','ktr','kso','ksr','f','Ra','i_T'});
    if isfile(out_csv)
        writetable(Trow, out_csv, 'WriteMode', 'Append');
    else
        writetable(Trow, out_csv);
    end

    if mod(idx, save_every) == 0 || idx == N_total
        fprintf('Finished %d / %d samples\n', idx, N_total);
    end
end

disp('HER dataset generation complete.');
