
%% ellipse_fit_demo.m
% Generates noisy points sampled from a known ellipse and recovers the
% ellipse parameters using Fitzgibbon's direct least-squares fit.

clear; close all; clc;

%% 1. Define the ground-truth ellipse

cx      = 10;             % center x
cy      = -5;             % center y
a_ax    = 5;              % semi-major axis
b_ax    = 10;             % semi-minor axis
phi     = deg2rad(30);    % rotation angle (radians)

n_points = 100;           % number of sample points
sigma    = 0.5;           % noise standard deviation

%% 2. Sample points on the ellipse and add Gaussian noise

theta = linspace(0, 2*pi, n_points + 1);
theta(end) = [];          % avoid duplicate point at 2*pi

% Points on the un-rotated, centered ellipse
x0 = a_ax * cos(theta);
y0 = b_ax * sin(theta);

% Rotate by phi and translate to (cx, cy)
R = [cos(phi) -sin(phi);
     sin(phi)  cos(phi)];

xy = R * [x0; y0] + [cx; cy];

x_clean = xy(1, :)';
y_clean = xy(2, :)';

% Add isotropic Gaussian noise
rng(1);                   % fixed seed for reproducibility
x = x_clean + sigma * randn(size(x_clean));
y = y_clean + sigma * randn(size(y_clean));

%% 3. Fit the ellipse using Fitzgibbon's method

a = fit_ellipse(x, y);

fprintf('Fitted conic coefficients [a b c d e f]:\n');
disp(a');

%% 4. Plot the true ellipse, noisy samples and fitted ellipse

figure;
hold on;
axis equal;
grid on;

% True (noise-free) ellipse
t_fine = linspace(0, 2*pi, 400);

xy_true = R * [a_ax*cos(t_fine);
               b_ax*sin(t_fine)] + [cx; cy];

plot(xy_true(1,:), xy_true(2,:), 'g-', ...
    'LineWidth', 1.5, ...
    'DisplayName', 'True ellipse');

% Noisy data points
plot(x, y, 'ko', ...
    'MarkerFaceColor', 'k', ...
    'MarkerSize', 4, ...
    'DisplayName', 'Noisy samples');

% Fitted ellipse
plot_conic(a, x, y);

legend('Location', 'bestoutside');
xlabel('x');
ylabel('y');
title(sprintf('Ellipse fit (Fitzgibbon method), \\sigma = %.2f', sigma));

%% 5. Local functions

function a = fit_ellipse(x, y)
    % Direct least-squares ellipse fit (Fitzgibbon et al., 1999).

    % Build design matrix
    D = [x.*x, x.*y, y.*y, x, y, ones(size(x))];

    % Build scatter matrix
    S = D' * D;

    % Build 6x6 constraint matrix
    C = zeros(6,6);
    C(1,3) = -2;
    C(2,2) = 1;
    C(3,1) = -2;

    % Solve generalized eigensystem
    [gevec, geval] = eig(S, C);

    % Find the negative finite eigenvalue
    [~, NegC] = find(geval < 0 & ~isinf(geval));

    % Get fitted parameters
    a = gevec(:, NegC);
end

function plot_conic(a, x, y)
    % Plot the zero level-set of a general conic:
    % a(1)*X^2 + a(2)*X*Y + a(3)*Y^2
    % + a(4)*X + a(5)*Y + a(6) = 0

    pad = 0.3 * max(range(x), range(y));

    xg = linspace(min(x) - pad, max(x) + pad, 400);
    yg = linspace(min(y) - pad, max(y) + pad, 400);

    [X, Y] = meshgrid(xg, yg);

    F = a(1)*X.^2 + a(2)*X.*Y + a(3)*Y.^2 ...
        + a(4)*X + a(5)*Y + a(6);

    [~, h] = contour(X, Y, F, [0 0], ...
        'r-', 'LineWidth', 1.5);

    h.DisplayName = 'Fitted ellipse';
end
