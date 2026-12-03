clc;
clear;
close all;

% Matrix A
A = [1 0 1;
    0 2 0;
    0 0 2];

% Matrix exponential using MATLAB
E1 = expm(A);

% Closed-form expression
E2 = [exp(1)  0  exp(2) - exp(1);
    0       exp(2)  0;
    0       0       exp(2)];

% Display results
disp('expm(A) =');
disp(E1);

disp('Closed-form expression =');
disp(E2);

% Difference
disp('Difference expm(A) - closed-form expression =');
disp(E1 - E2);

% Numerical verification
tol = 1e-12;

if norm(E1 - E2, 'fro') < tol
    disp('Verification successful: both matrices are equal.');
else
    disp('Matrices are NOT equal.');
end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Closed-form expression =
% 2.7183         0    4.6708
% 0    7.3891         0
% 0         0    7.3891
% 
% Difference expm(A) - closed-form expression =
% 0     0     0
% 0     0     0
% 0     0     0
% 
% Verification successful: both matrices are equal.