clc;
clear;
close all;

% Matrix A
A = sym([ 2  1  0  0  0  0;
    -1  3  1  0  0  0;
    -1  0  4  0  0  0;
    0  0  0  0  1  2;
    0  0  0 -3  4  2;
    0  0  0 -5  1  7]);

% Jordan canonical form
[P, J] = jordan(A);

disp('Jordan canonical form J:');
disp(J);

disp('Transformation matrix P:');
disp(P);

% Verification: P^(-1) * A * P = J
disp('Verification: P^(-1) * A * P');
disp(simplify(inv(P) * A * P));

% Numerical verification error
err = double(norm(inv(P) * A * P - J, 'fro'));

fprintf('Verification error: %.2e\n', err);
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Jordan canonical form J:
% [3, 1, 0, 0, 0, 0]
% [0, 3, 1, 0, 0, 0]
% [0, 0, 3, 0, 0, 0]
% [0, 0, 0, 5, 0, 0]
% [0, 0, 0, 0, 3, 1]
% [0, 0, 0, 0, 0, 3]
% 
% Transformation matrix P:
% [1, -1, 1,  0,  0, 0]
% [1,  0, 0,  0,  0, 0]
% [1,  0, 1,  0,  0, 0]
% [0,  0, 0, -1, -1, 2]
% [0,  0, 0, -1, -1, 1]
% [0,  0, 0, -2, -1, 2]
% 
% Verification: P^(-1) * A * P
% [3, 1, 0, 0, 0, 0]
% [0, 3, 1, 0, 0, 0]
% [0, 0, 3, 0, 0, 0]
% [0, 0, 0, 5, 0, 0]
% [0, 0, 0, 0, 3, 1]
% [0, 0, 0, 0, 0, 3]
% 
% Verification error: 0.00e+00