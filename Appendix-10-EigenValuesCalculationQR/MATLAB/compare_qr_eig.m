%% compare_qr_eig.m
%
% Compares MATLAB's built-in eigenvalue solver against a pedagogical
% implementation of the shifted QR algorithm.
%
% The custom implementation:
%   1) Reduces A to upper Hessenberg form using Householder reflectors.
%   2) Selects a single shift from the trailing 2-by-2 block.
%   3) Explicitly computes the QR factorization of H - mu*I using
%      Givens rotations.
%   4) Forms the next iterate as H_new = R*Q + mu*I.
%   5) Deflates converged eigenvalues and repeats.
%
% The shift is selected as the eigenvalue of the trailing 2-by-2 block
% closest to its bottom-right entry. This is a single-shift strategy;
% it is not generally called the Wilkinson shift for nonsymmetric matrices.
%
% This is an explicit shifted QR implementation, not an implicit
% Francis QR implementation with bulge chasing.
%
% For random square matrices of increasing size (n >= 4), compares:
%   - The 2-norm of the difference between eigenvalue vectors paired
%     using greedy nearest-neighbour matching.
%
% Results are summarized in a table and two plots (accuracy and timing).

clear; clc; close all;
rng(1);                      % reproducible random matrices

%% ------------------------- Configuration -------------------------
sizes      = [4 6 8 10 15 20 30 40 60 80];  % matrix sizes to test (n >= 4)
numTrials  = 5;                              % random matrices per size

nSizes = numel(sizes);
avgErr   = zeros(nSizes,1);   % average Frobenius-norm error of eigenvalues
avgTimeBuiltin = zeros(nSizes,1);
avgTimeCustom  = zeros(nSizes,1);
avgHessErr     = zeros(nSizes,1); % sanity check: ||A - Q*H*Q'||_F

fprintf('%-6s %-10s %-16s %-16s %-16s\n', ...
    'n', 'trials', 'eig err (F)', 't_builtin (s)', 't_custom (s)');
fprintf('%s\n', repmat('-',1,66));

for i = 1:nSizes
    n = sizes(i);

    errTrials      = zeros(numTrials,1);
    tBuiltinTrials = zeros(numTrials,1);
    tCustomTrials  = zeros(numTrials,1);
    hessErrTrials  = zeros(numTrials,1);

    for t = 1:numTrials
        A = randn(n);

        % ----- MATLAB built-in (reference) -----
        tic;
        lambdaBuiltin = eig(A);
        tBuiltinTrials(t) = toc;

        % ----- Custom Hessenberg + shifted QR (Householder/Givens) -----
        tic;
        [lambdaCustom, H0, Q] = custom_qr_eigenvalues(A);
        tCustomTrials(t) = toc;

        % Sanity check of the Hessenberg reduction itself: A = Q*H0*Q'
        hessErrTrials(t) = norm(A - Q*H0*Q', 'fro');

        % Align both eigenvalue sets via nearest-neighbour matching.
        [lb, lc] = matchEigenvalues(lambdaBuiltin, lambdaCustom);

        errTrials(t) = norm(lb - lc, 'fro');   % Frobenius norm (vector -> 2-norm)
    end

    avgErr(i)         = mean(errTrials);
    avgTimeBuiltin(i)  = mean(tBuiltinTrials);
    avgTimeCustom(i)   = mean(tCustomTrials);
    avgHessErr(i)      = mean(hessErrTrials);

    fprintf('%-6d %-10d %-16.3e %-16.3e %-16.3e\n', ...
        n, numTrials, avgErr(i), avgTimeBuiltin(i), avgTimeCustom(i));
end

fprintf('\nAverage ||A - Q*H0*Q''||_F over all trials/sizes: %.3e (Hessenberg reduction sanity check)\n', ...
    mean(avgHessErr));

%% ------------------------------ Plots ------------------------------

figure('Name','Eigenvalue error');
semilogy(sizes, avgErr, '-o', 'LineWidth', 1.5, 'MarkerSize', 6);
grid on;
xlabel('Matrix size n');
ylabel('Frobenius norm of eigenvalue difference');
title('Accuracy: custom Hessenberg+QR solver vs MATLAB eig');

figure('Name','Execution time');
semilogy(sizes, avgTimeBuiltin, '-o', 'LineWidth', 1.5, 'MarkerSize', 6); hold on;
semilogy(sizes, avgTimeCustom,  '-s', 'LineWidth', 1.5, 'MarkerSize', 6);
grid on;
xlabel('Matrix size n');
ylabel('Average execution time (s)');
legend('MATLAB eig (built-in)', 'Custom Hessenberg + shifted QR', 'Location', 'northwest');
title('Execution time comparison');


%% ===================================================================
%                        LOCAL FUNCTIONS
%  ===================================================================

function [aMatched, bMatched] = matchEigenvalues(a, b)
% MATCHEIGENVALUES  Greedy nearest-neighbour pairing between two
% complex eigenvalue vectors of the same length.

    n = numel(a);
    aMatched = zeros(n,1);
    bMatched = zeros(n,1);
    remaining = b;

    for i = 1:n
        [~, k] = min(abs(remaining - a(i)));
        aMatched(i) = a(i);
        bMatched(i) = remaining(k);
        remaining(k) = [];
    end
end


function [lambda, H0, Q, Hfinal] = custom_qr_eigenvalues(A)
% CUSTOM_QR_EIGENVALUES  Eigenvalues of A via Hessenberg reduction
% (Householder reflectors) followed by explicit shifted QR iteration.
% Each step computes the QR factorization of H - mu*I using Givens
% rotations and forms H_new = R*Q + mu*I.
%
% Everything is carried out in complex arithmetic so that complex
% conjugate eigenvalue pairs of real matrices are handled directly by a
% single (complex) shift, without needing the real double-shift trick.
%
%   [lambda, H0, Q, Hfinal] = custom_qr_eigenvalues(A)
%
%   lambda : n x 1 vector of computed eigenvalues
%   H0     : the Hessenberg matrix BEFORE the QR iterations, satisfying
%            A = Q*H0*Q' exactly (up to roundoff). Use this -- not
%            Hfinal -- for any A = Q*H*Q' sanity check.
%   Q      : unitary matrix from the initial Hessenberg reduction
%   Hfinal : the matrix AFTER all shifted QR iterations (nearly upper
%            triangular, diagonal entries = lambda). Q does NOT map A to
%            Hfinal, since the QR-iteration rotations are not accumulated
%            into Q -- Hfinal is returned only for inspection/diagnostics.

    if ndims(A) ~= 2 || size(A,1) ~= size(A,2)
        error('Input A must be a square matrix.');
    end
    n = size(A,1);
    Ac = complex(A);

    [H0, Q] = hessenberg_householder(Ac);   % A = Q * H0 * Q'
    H = H0;

    lambda = zeros(n,1);
    m = n;                      % size of the still-active trailing block
    tol = 1e-13;
    maxIter = 1000*n;            % safety cap
    iter = 0;

    while m > 1 && iter < maxIter
        iter = iter + 1;

        % ---- Deflation test ----
        subdiag = abs(H(m, m-1));
        scale   = abs(H(m-1,m-1)) + abs(H(m,m));
        if subdiag == 0 || (scale > 0 && subdiag <= tol*scale)
            lambda(m) = H(m,m);
            m = m - 1;
            continue;
        end

        % ---- Single shift selected from trailing 2x2 block ----
        T = H(m-1:m, m-1:m);
        shifts = eig(T);
        d = H(m,m);
        [~, j] = min(abs(shifts - d));
        mu = shifts(j);

        % ---- One explicit shifted QR step via Givens rotations ----
        Hm = H(1:m,1:m) - mu*eye(m);
        Qacc = eye(m);

        for k = 1:m-1
            x = Hm(k,k);
            y = Hm(k+1,k);
            r = hypot(abs(x), abs(y));
            if r == 0
                c_ = 1; s_ = 0;
            else
                c_ = conj(x)/r;
                s_ = conj(y)/r;
            end
            G = [c_, s_; -conj(s_), conj(c_)];   % Givens rotation, G*[x;y] = [r;0]

            Hm(k:k+1,:)   = G * Hm(k:k+1,:);
            Qacc(:,k:k+1) = Qacc(:,k:k+1) * G';
        end

        H(1:m,1:m) = Hm*Qacc + mu*eye(m);   % H_new = R*Q + mu*I
    end

    if m > 1
        error('QR iteration did not converge within maxIter.');
    end
    if m == 1
        lambda(1) = H(1,1);
    end

    Hfinal = H;   % H0 (returned above) is untouched by the iteration
end


function [H, Q] = hessenberg_householder(A)
% HESSENBERG_HOUSEHOLDER  Reduce A to upper Hessenberg form using
% Householder reflectors (unitary similarity transformations), so that
%       A = Q * H * Q'
% with H upper Hessenberg and Q unitary.

    n = size(A,1);
    H = A;
    Q = eye(n);

    for k = 1:n-2
        x = H(k+1:n, k);

        if norm(x) == 0
            continue;
        end

        % Choose the reflector sign to avoid cancellation
        if x(1) == 0
            phase = 1;
        else
            phase = exp(1i*angle(x(1)));
        end
        alpha = -phase*norm(x);

        e1 = zeros(length(x),1);
        e1(1) = 1;

        v = x - alpha*e1;
        nv = norm(v);
        if nv == 0
            continue;
        end
        v = v / nv;

        % Apply similarity transform  H <- P*H*P,  P = I - 2 v v^*
        H(k+1:n, :) = H(k+1:n, :) - 2*v*(v' * H(k+1:n, :));
        H(:, k+1:n) = H(:, k+1:n) - 2*(H(:, k+1:n) * v)*v';

        % Accumulate Q so that A = Q*H*Q'
        Q(:, k+1:n) = Q(:, k+1:n) - 2*(Q(:, k+1:n) * v)*v';
    end
end