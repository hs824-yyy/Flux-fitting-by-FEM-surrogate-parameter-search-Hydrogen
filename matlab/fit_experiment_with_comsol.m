function fit_experiment_with_comsol
%FIT_EXPERIMENT_WITH_COMSOL  Bayesian optimization of HER approach-curve parameters
% using direct COMSOL solves (no surrogate).
%
% Optimized: flux, kto, cbH2, y_shift
% Fixed:     z_shift, ksr, kso, geometry
%
% Requires Statistics and Machine Learning Toolbox and COMSOL LiveLink for MATLAB.

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(this_dir);

V             = 1;
z_undeformed  = 0;
ksr_value     = 0;
kso_value     = 0.001;
penalty1_z_lo = 0.05;
penalty1_z_hi = 0.15;
penalty2_z_lo = 0.25;
penalty2_z_hi = 0.35;
penalty_edge  = 0.15;
z_shift       = 0;
z_match_tol   = 1e-4;

dataFile     = fullfile(root_dir, 'data', 'experimental', 'HERrawdata_lowess_smoothed.xlsx');
samplingFile = fullfile(root_dir, 'data', 'experimental', 'HERrawdata_adaptive_sampling.xlsx');
modelFile    = fullfile(root_dir, 'comsol_models', 'ApproachingCurve2D_HER_fitting_20251203.mph');
posteriorOutXlsx = fullfile(root_dir, 'outputs', 'HER_bayesopt_posterior_summary.xlsx');

vars = [
    optimizableVariable('flux',       [1.3e4, 2.5e4], 'Type', 'real')
    optimizableVariable('kto_value',  [0.1, 15],      'Type', 'real')
    optimizableVariable('cbH2_value', [0.000, 0.005], 'Type', 'real')
    optimizableVariable('y_shift',    [-0.3, 0],      'Type', 'real')
    ];

MaxObjectiveEvaluations = 200;
LocalPosteriorSamples   = 50;
LocalSpanFrac           = 0.08;

if ~isfile(dataFile)
    error('Missing %s. Put the LOWESS-smoothed Excel curve there, or edit dataFile.', dataFile);
end

T = readtable(dataFile);
numCols = size(T, 2);
if mod(numCols, 2) ~= 0
    error('T table column count is not even; expected paired x,y columns.');
end
numGroups = numCols / 2;
xColIdx = (V-1)*2 + 1;
yColIdx = (V-1)*2 + 2;
xData = T{:, xColIdx};
yData = T{:, yColIdx};
validIdx = ~isnan(xData) & ~isnan(yData);
xData = xData(validIdx);
yData = yData(validIdx);
WorkzoneData = [xData, yData];

dfSampling = readtable(samplingFile);
disZList = dfSampling{2:end, V};
disZList = double(disZList(:));

x_exp = WorkzoneData(:, 1);
y_exp = WorkzoneData(:, 2);
interp_func = @(xq) interp1(x_exp, y_exp, xq, 'pchip', 'extrap');

model = mphload(modelFile);
model.param.set('L', '1 [nm]');
model.param.set('H', '5 [um]');
model.param.set('Ra', '10 [nm]');

optState = struct();
optState.iter = 0;
optState.figTag = 'HER_bayesopt_curve';

results = bayesopt(@objectiveFcn, vars, ...
    'IsObjectiveDeterministic', true, ...
    'AcquisitionFunctionName', 'expected-improvement-per-second', ...
    'MaxObjectiveEvaluations', MaxObjectiveEvaluations, ...
    'Verbose', 1, ...
    'PlotFcn', {@plotObjectiveModel, @plotMinObjective, @bayesPlotFcn}, ...
    'UseParallel', false);

Xbest = results.XAtMinObjective;
fmin  = results.MinObjective;
fprintf('\n========== Optimization finished ==========\n');
fprintf('Min objective: %.8g\n', fmin);
disp(Xbest);

Y = results.ObjectiveTrace(:);
Xtrace = results.XTrace;
names = {'flux','kto_value','cbH2_value','y_shift'};
lb = [vars(1).Range(1), vars(2).Range(1), vars(3).Range(1), vars(4).Range(1)];
ub = [vars(1).Range(2), vars(2).Range(2), vars(3).Range(2), vars(4).Range(2)];
xbestVec = [Xbest.flux, Xbest.kto_value, Xbest.cbH2_value, Xbest.y_shift];
halfSpan = (ub - lb) * LocalSpanFrac;

extraMat = zeros(LocalPosteriorSamples, numel(names));
extraY = zeros(LocalPosteriorSamples, 1);
for i = 1:LocalPosteriorSamples
    xloc = xbestVec + (2 * rand(1, numel(names)) - 1) .* halfSpan;
    xloc = max(lb, min(ub, xloc));
    Xloc = struct('flux', xloc(1), 'kto_value', xloc(2), 'cbH2_value', xloc(3), 'y_shift', xloc(4));
    extraY(i) = objectiveFcn(Xloc);
    extraMat(i, :) = xloc;
end
extraX = array2table(extraMat, 'VariableNames', names);
Xpost = [Xtrace; extraX];
Ypost = [Y; extraY];
dYpost = Ypost - min(Ypost);
iqrY = prctile(Ypost, 75) - prctile(Ypost, 25);
tau = max(1e-9, 0.25 * iqrY);
logw = -dYpost ./ tau;
logw = logw - max(logw);
w = exp(logw);
w = w / sum(w);
Neff = 1 / sum(w.^2);

postMean = zeros(numel(names), 1);
postStd  = zeros(numel(names), 1);
ciLo     = zeros(numel(names), 1);
ciHi     = zeros(numel(names), 1);
for k = 1:numel(names)
    v = Xpost.(names{k})(:);
    mu = sum(w .* v);
    sd = sqrt(max(sum(w .* (v - mu).^2), 0));
    ci = weightedQuantile(v, w, [0.025, 0.975]);
    postMean(k) = mu; postStd(k) = sd; ciLo(k) = ci(1); ciHi(k) = ci(2);
    fprintf('%s: mean=%.8g  std=%.8g  95%%=[%.8g, %.8g]\n', names{k}, mu, sd, ci(1), ci(2));
end

if ~exist(fileparts(posteriorOutXlsx), 'dir')
    mkdir(fileparts(posteriorOutXlsx));
end
bestTbl = table(Xbest.flux, Xbest.kto_value, Xbest.cbH2_value, z_shift, Xbest.y_shift, ...
    fmin, tau, Neff, numel(Y), numel(extraY), numel(Ypost), ...
    'VariableNames', {'flux','kto_value','cbH2_value','z_shift','y_shift', ...
    'min_objective','posterior_tau','posterior_neff','n_bayesopt','n_extra_local','n_total'});
uncertaintyTbl = table(string(names(:)), postMean, postStd, ciLo, ciHi, ...
    'VariableNames', {'parameter','post_mean','post_std','ci95_lo','ci95_hi'});
writetable(bestTbl, posteriorOutXlsx, 'Sheet', 'BestParams');
writetable(uncertaintyTbl, posteriorOutXlsx, 'Sheet', 'Uncertainty');
fprintf('Wrote %s\n', posteriorOutXlsx);

    function objective = objectiveFcn(X)
        flux       = X.flux;
        kto_value  = X.kto_value;
        cbH2_value = X.cbH2_value;
        y_shift    = X.y_shift;

        x_new = disZList;
        y_new = interp_func(x_new);
        x_filtered = x_new(x_new >= z_undeformed);
        x_undeformed_shifted = (x_filtered(:) - z_undeformed + z_shift).';
        if isempty(x_undeformed_shifted)
            error('No points with z >= z_undeformed');
        end

        model.study('std1').feature('param2').set('plistarr', sprintf('%g ', x_undeformed_shifted));
        model.param.set('cbH2', [num2str(cbH2_value) ' [mmol/L]']);
        model.param.set('kto', [num2str(kto_value) ' [cm/s]']);
        model.param.set('ksr', [num2str(ksr_value) ' [cm/s]']);
        model.param.set('kso', [num2str(kso_value) ' [cm/s]']);
        model.param.set('f', [num2str(flux) ' [nmol/(cm^2*s)]']);
        mphrun(model);

        haha = model.result.numerical('int2');
        tbl = model.result.table.create('tbl5', 'Table');
        haha.set('table', 'tbl5');
        haha.setResult;
        str = mphtable(model, 'tbl5');
        tbl_data = str.data;
        model.result.table.remove('tbl5');

        idx_post = x_new >= z_undeformed;
        x_exp_post = x_new(idx_post);
        y_exp_post = y_new(idx_post);
        n_post = numel(x_exp_post);
        y_sim = tbl_data(end-n_post+1:end, 2) + y_shift;
        z_param_curve = tbl_data(end-n_post+1:end, 1);
        z_phys_sim = z_param_curve + z_undeformed - z_shift;

        rmse_core = sqrt(mean((y_sim(:) - y_exp_post(:)).^2));
        mask_pen1 = (x_exp_post >= penalty1_z_lo) & (x_exp_post <= penalty1_z_hi);
        mask_pen2 = (x_exp_post >= penalty2_z_lo) & (x_exp_post <= penalty2_z_hi);
        pen1 = 0; pen2 = 0;
        if any(mask_pen1)
            pen1 = 2 * (1 / (1 + exp(-20 * (max(abs(y_sim(mask_pen1) - y_exp_post(mask_pen1))) - penalty_edge))));
        end
        if any(mask_pen2)
            pen2 = 2 * (1 / (1 + exp(-20 * (max(abs(y_sim(mask_pen2) - y_exp_post(mask_pen2))) - penalty_edge))));
        end
        objective = 0.2*rmse_core + pen1 + pen2;

        optState.last_x_exp = x_exp_post;
        optState.last_y_exp = y_exp_post;
        optState.last_x_sim = z_phys_sim;
        optState.last_y_sim = y_sim;
        optState.last_rmse_core = rmse_core;
        optState.last_penalty = pen1 + pen2;
        optState.last_X = X;
        optState.last_objective = objective;
        optState.last_z_mismatch = max(abs(z_phys_sim(:) - x_exp_post(:)));
        optState.last_penalty_n1 = nnz(mask_pen1);
        optState.last_penalty_n2 = nnz(mask_pen2);
    end

    function stop = bayesPlotFcn(resultsIn, state)
        stop = false;
        if ~strcmp(state, 'iteration')
            return
        end
        optState.iter = optState.iter + 1;
        X = resultsIn.XTrace(end,:);
        fval = resultsIn.ObjectiveTrace(end);
        fprintf('[%4d] Obj=%.6g | flux=%.6g kto=%.6g cbH2=%.6g y_shift=%.6g\n', ...
            optState.iter, fval, X.flux, X.kto_value, X.cbH2_value, X.y_shift);
        if ~isfield(optState, 'last_x_sim')
            return
        end
        h_fig = findobj('Type', 'figure', 'Tag', optState.figTag);
        if isempty(h_fig)
            h_fig = figure('Tag', optState.figTag);
        else
            figure(h_fig);
        end
        clf(h_fig);
        plot(optState.last_x_exp, optState.last_y_exp, '-o', 'LineWidth', 1.2); hold on;
        plot(optState.last_x_sim, optState.last_y_sim, '-x', 'LineWidth', 1.2);
        xline(z_undeformed, '--', 'Color', 'k');
        hold off;
        xlabel('z'); ylabel('i_T');
        legend('exp', 'model');
        title(sprintf('eval=%d  Obj=%.5f  RMSE=%.5f', optState.iter, fval, optState.last_rmse_core));
        grid on; drawnow;
    end

    function qv = weightedQuantile(x, wq, q)
        [xs, idx] = sort(x(:));
        ws = wq(idx);
        ws = ws / sum(ws);
        cdf = cumsum(ws);
        qv = interp1(cdf, xs, q(:), 'linear', 'extrap');
    end
end
