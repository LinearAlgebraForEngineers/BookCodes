%% Chapter 14: Recursive Least Squares (RLS)
% Estimate the slope and intercept of a straight-line model:
%       y = a*x + b
%
% The parameters are updated recursively as each measurement arrives.

clear; close all; clc;

%% Generate measurements

a_true = 2.0;
b_true = 1.0;

N = 100;
x = linspace(0, 10, N);
sigma = 0.5;

rng(1);
y = a_true*x + b_true + sigma*randn(size(x));

%% Initialize the RLS algorithm

theta = [0; 0];       % [slope; intercept]
P = 1000*eye(2);      % Initial parameter covariance matrix

theta_history = zeros(2, N);

%% Recursive estimation

for k = 1:N
    phi = [x(k); 1];

    % RLS gain (unit measurement-noise variance)
    K = P*phi/(1 + phi'*P*phi);

    % Measurement prediction error (innovation)
    innovation = y(k) - phi'*theta;

    % Update parameter estimates
    theta = theta + K*innovation;

    % Update covariance matrix
    P = (eye(2) - K*phi')*P;

    theta_history(:, k) = theta;
end

%% Display final estimates

fprintf('True slope:      %.6f\\n', a_true);
fprintf('Estimated slope: %.6f\\n', theta(1));
fprintf('True intercept:  %.6f\\n', b_true);
fprintf('Estimated intercept: %.6f\\n', theta(2));

%% Plot measurements and estimated model

figure;
plot(x, y, 'o');
hold on;
plot(x, a_true*x + b_true, 'LineWidth', 2);
plot(x, theta(1)*x + theta(2), '--', 'LineWidth', 2);
xlabel('x');
ylabel('y');
legend('Measurements', 'True model', 'RLS estimate', 'Location', 'best');
title('Recursive Least Squares: Straight-Line Estimation');
grid on;

%% Plot convergence of the slope estimate

figure;
plot(1:N, theta_history(1, :), 'LineWidth', 2);
hold on;
plot(1:N, a_true*ones(1, N), '--', 'LineWidth', 2);
xlabel('Measurement number');
ylabel('Slope estimate');
legend('Estimated slope', 'True slope', 'Location', 'best');
title('RLS Convergence');
grid on;
