%% Overlay one COMSOL HER solve on experimental approach-curve data
clear; clc;

this_dir = fileparts(mfilename('fullpath'));
root_dir = fileparts(this_dir);

kto_value  = 2.2477526;
cbH2_value = 0.0028225201;
y_shift    = -0.043264053;
z_shift    = 0.00;
flux       = 7678.7178;
V          = 1;
z_undeformed = 0.0;
ksr_value  = 0;
kso_value  = 0.001;

dataFile = fullfile(root_dir, 'data', 'experimental', 'HERrawdata_lowess_smoothed.xlsx');
rawFile  = fullfile(root_dir, 'data', 'experimental', 'HERrawdata.xlsx');
samplingFile = fullfile(root_dir, 'data', 'experimental', 'HERrawdata_adaptive_sampling.xlsx');
modelFile = fullfile(root_dir, 'comsol_models', 'ApproachingCurve2D_HER_fitting_20251203.mph');

T = readtable(dataFile);
T_raw = readtable(rawFile);
model = mphload(modelFile);
model.param.set('L', '1 [nm]');
model.param.set('H', '5 [um]');
model.param.set('Ra', '30 [nm]');

numCols = size(T, 2);
xColIdx = (V-1)*2 + 1;
yColIdx = (V-1)*2 + 2;
xData = T{:, xColIdx};
yData = T{:, yColIdx};
validIdx = ~isnan(xData) & ~isnan(yData);
x = xData(validIdx);
y = yData(validIdx);
interp_func = @(xq) interp1(x, y, xq, 'pchip', 'extrap');

dfSampling = readtable(samplingFile);
disZList = dfSampling{2:end, V};
x_new = disZList;
x_filtered = x_new(x_new >= z_undeformed);
x_undeformed_shifted = x_filtered - z_undeformed + z_shift;
nInterp = 15;
if ~isempty(x_undeformed_shifted)
    first_val = x_undeformed_shifted(1);
    interpolated_points = linspace(0, first_val, nInterp+2);
    interpolated_points = interpolated_points(2:end-1);
    x_undeformed_shifted = [0, 0.0001, 0.0005, 0.001, 0.005, interpolated_points, x_undeformed_shifted'];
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

x_filtered_plot = tbl_data(:,1) + z_undeformed - z_shift;
y_sim = tbl_data(:,2) + y_shift;
xData_raw = T_raw{:, xColIdx};
yData_raw = T_raw{:, yColIdx};

figure;
plot(x, y, '-o', xData_raw, yData_raw, '.', x_filtered_plot, y_sim, '-x', 'LineWidth', 1.5);
xline(z_undeformed, '--', 'Color', 'k');
xlabel('dis_z (um)');
ylabel('i_T (pA)');
legend('LOWESS experiment', 'raw experiment', 'COMSOL');
title(sprintf('flux=%.2f, kto=%.3g, kso=%.3g, ksr=%.3g, cbH2=%.3g, y_{shift}=%.3g', ...
    flux, kto_value, kso_value, ksr_value, cbH2_value, y_shift));
grid on;
