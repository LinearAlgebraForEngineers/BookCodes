clear; close all; clc;
N = 16;
n = 0:N-1;

x = sin(2*pi*n/N) + 0.5*(n >= 8);

% Unitary DFT
X = fft(x)/sqrt(N);

% Normalized Hadamard transform
H = hadamard(N)/sqrt(N);
XH = H*x(:);

% Simple Haar transform using pairwise averages/differences
xh = x(:);
a = (xh(1:2:end) + xh(2:2:end))/sqrt(2);
d = (xh(1:2:end) - xh(2:2:end))/sqrt(2);

% First-level Haar coefficients:
cHaar = [a; d];

figure;
subplot(3,1,1);
stem(abs(X));
title('Magnitude of unitary DFT coefficients');

subplot(3,1,2);
stem(abs(XH));
title('Magnitude of Hadamard coefficients');

subplot(3,1,3);
stem(abs(cHaar));
title('First-level Haar coefficients');
