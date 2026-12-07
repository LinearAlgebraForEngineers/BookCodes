
% Least Squares: Normal Equations versus QR

x = linspace(0,1,20)';
A = [ones(size(x)), x, x.^2, x.^3, x.^4, x.^5];

b = exp(x);

% Normal equations
x_normal = (A'*A)\(A'*b);

% QR factorization
[Q,R] = qr(A,0);
x_qr = R\(Q'*b);

% SVD
x_svd = pinv(A)*b;

fprintf('cond(A) = %e\n',cond(A));
fprintf('cond(A''*A) = %e\n',cond(A'*A));

fprintf('||A*x_normal-b|| = %e\n', ...
        norm(A*x_normal-b));

fprintf('||A*x_qr-b|| = %e\n', ...
        norm(A*x_qr-b));

fprintf('||A*x_svd-b|| = %e\n', ...
        norm(A*x_svd-b));
