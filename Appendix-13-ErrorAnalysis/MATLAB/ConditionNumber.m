
% Condition Number from the SVD

epsilon = 1e-6;

A = [1 1;
     1 1+epsilon];

[U,S,V] = svd(A);

sigma = diag(S);
kappa = sigma(1)/sigma(end);

disp('Singular values:')
disp(sigma)

disp('Condition number:')
disp(kappa)

disp('cond(A):')
disp(cond(A))
