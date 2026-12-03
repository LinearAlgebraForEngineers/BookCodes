
% compare_specific_system.m
clc;
clear;
close all;

% --------------------------------------------------
% Define the system
% --------------------------------------------------

n = 500;
A = rand(n, n);
b = rand(n, 1);

% --------------------------------------------------
% Cramer's rule
% --------------------------------------------------

tic;
x_cramer = cramer(A, b);
t_cramer = toc;

% --------------------------------------------------
% Gaussian elimination
% --------------------------------------------------

tic;
x_gauss = gauss(A, b);
t_gauss = toc;

% --------------------------------------------------
% MATLAB built-in solution (verification)
% --------------------------------------------------

x_MATLAB = A \ b;

% --------------------------------------------------
% Display results
% --------------------------------------------------

disp('Difference (Cramer - Gauss):');
disp(norm(x_cramer - x_gauss));

disp('Difference (Gauss - MATLAB):');
disp(norm(x_gauss - x_MATLAB));

fprintf('Time Cramer: %.6e s\n', t_cramer);
fprintf('Time Gauss:  %.6e s\n', t_gauss);


% ==================================================
% Cramer's rule
% ==================================================

function x = cramer(A, b)

    [n, m] = size(A);

    if n ~= m || length(b) ~= n
        error('A must be square and b must have compatible dimensions.');
    end

    detA = det(A);

    if rcond(A) < eps || detA == 0
        error('Matrix is singular or numerically singular.');
    end

    x = zeros(n, 1);

    for i = 1:n
        Ai = A;
        Ai(:, i) = b;
        x(i) = det(Ai) / detA;
    end

end


% ==================================================
% Gaussian elimination with partial pivoting
% ==================================================

function x = gauss(A, b)

    [n, m] = size(A);

    if n ~= m || length(b) ~= n
        error('A must be square and b must have compatible dimensions.');
    end

    Ab = [A, b];

    % Forward elimination with partial pivoting

    for k = 1:n-1

        % Pivot selection
        [~, p] = max(abs(Ab(k:n, k)));
        p = p + k - 1;

        % Check pivot
        if abs(Ab(p, k)) < eps * norm(A, inf)
            error('Matrix is singular or numerically singular.');
        end

        % Row interchange
        if p ~= k
            Ab([k, p], :) = Ab([p, k], :);
        end

        % Elimination
        for i = k+1:n

            m_factor = Ab(i, k) / Ab(k, k);

            Ab(i, k:end) = Ab(i, k:end) ...
                         - m_factor * Ab(k, k:end);

        end
    end

    % Check final pivot
    if abs(Ab(n, n)) < eps * norm(A, inf)
        error('Matrix is singular or numerically singular.');
    end

    % Back substitution

    x = zeros(n, 1);

    for i = n:-1:1

        x(i) = (Ab(i, end) ...
              - Ab(i, i+1:n) * x(i+1:n)) / Ab(i, i);

    end

end
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% Difference (Cramer - Gauss):
% 4.3768e-10
% 
% Difference (Gauss - MATLAB):
% 4.2468e-10
% 
% Time Cramer: 9.269903e-01 s
% Time Gauss:  4.396527e-01 s