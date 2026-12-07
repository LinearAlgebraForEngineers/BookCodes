
%% Chapter 14: Kalman Filter for Position and Velocity Estimation
% Estimate the position and velocity of an object moving at constant
% velocity, using noisy position measurements.
%
% State vector:
%       x_k = [position; velocity]
%
% Measurement:
%       y_k = position + measurement noise

clear; close all; clc;

%% Define the state-space model

dt = 0.1;
N = 200;

F = [1 dt;
     0  1];

H = [1 0];

% Process-noise covariance
Q = [0.001 0;
     0     0.01];

% Measurement-noise variance
R = 0.25;

%% Initialize the filter

xhat = [0; 0];       % Initial state estimate
P = eye(2);          % Initial estimation-error covariance

%% Simulate the true motion and generate measurements

xtrue = zeros(2, N);
y = zeros(1, N);

xtrue(:, 1) = [0; 1];

% Constant-velocity motion model
for k = 2:N
    xtrue(:, k) = F*xtrue(:, k-1);
end

% Noisy position measurements
rng(2);
y = xtrue(1, :) + sqrt(R)*randn(1, N);

%% Run the Kalman filter

xhat_history = zeros(2, N);

for k = 1:N

    % Prediction step
    xpred = F*xhat;
    Ppred = F*P*F' + Q;

    % Measurement update
    innovation = y(k) - H*xpred;
    S = H*Ppred*H' + R;
    K = Ppred*H'/S;

    xhat = xpred + K*innovation;

    % Joseph form covariance update
    I = eye(2);
    P = (I - K*H)*Ppred*(I - K*H)' + K*R*K';

    xhat_history(:, k) = xhat;
end

%% Plot position estimate

figure;
plot(1:N, xtrue(1, :), 'LineWidth', 2);
hold on;
plot(1:N, y, '.', 'MarkerSize', 8);
plot(1:N, xhat_history(1, :), '--', 'LineWidth', 2);
xlabel('Sample');
ylabel('Position');
legend('True position', 'Measurements', 'Kalman estimate', ...
       'Location', 'best');
title('Kalman Filter: Position Estimation');
grid on;

%% Plot velocity estimate

figure;
plot(1:N, xtrue(2, :), 'LineWidth', 2);
hold on;
plot(1:N, xhat_history(2, :), '--', 'LineWidth', 2);
xlabel('Sample');
ylabel('Velocity');
legend('True velocity', 'Kalman estimate', 'Location', 'best');
title('Kalman Filter: Velocity Estimation');
grid on;
