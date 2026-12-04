clear; close all; clc;
rng(42);

%% 1. Generate points close to a plane
N = 1000;
x = 4*rand(N,1) - 2;
y = 4*rand(N,1) - 2;
sigma_noise = 0.08;
noise = sigma_noise*randn(N,1);
z = 0.15*x + 0.10*y + 1 + noise;
X = [x y z];

%% 2. Center the data
mu = mean(X,1);
Xc = X - mu;

%% 3. Covariance matrix
Sigma = cov(Xc);

%% 4. Eigenvalue decomposition
[V,D] = eig(Sigma);

% Sort eigenvalues in decreasing order
[lambda,idx] = sort(diag(D),'descend');
V = V(:,idx);

%% 5. Display PCA results
fprintf('\nMean vector:\n');
disp(mu);

fprintf('Covariance matrix:\n');
disp(Sigma);

fprintf('Eigenvalues:\n');
disp(lambda);

fprintf('Principal directions:\n');
disp(V);

explained = 100*lambda/sum(lambda);
fprintf('Explained variance (%%):\n');
disp(explained);

%% 6. Compare estimated and theoretical normal vectors
n_est = V(:,3);
n_theoretical = [-0.15; -0.10; 1];
n_theoretical = n_theoretical/norm(n_theoretical);

% Eigenvector sign is arbitrary
if dot(n_est,n_theoretical) < 0
    n_est = -n_est;
end

angle_error = acosd(min(1,max(-1,dot(n_est,n_theoretical))));

fprintf('Estimated normal vector:\n');
disp(n_est);

fprintf('Theoretical normal vector:\n');
disp(n_theoretical);

fprintf('Angular error (degrees): %.4f\n',angle_error);

%% 7. Construct the PCA plane
scores = Xc*V(:,1:2);

u = linspace(min(scores(:,1)),max(scores(:,1)),30);
v = linspace(min(scores(:,2)),max(scores(:,2)),30);

[U,Vgrid] = meshgrid(u,v);

P = mu' + V(:,1)*U(:)' + V(:,2)*Vgrid(:)';

Xp = reshape(P(1,:),size(U));
Yp = reshape(P(2,:),size(U));
Zp = reshape(P(3,:),size(U));

%% 8. Plot original points and estimated plane
figure('Color','w');

scatter3(X(:,1),X(:,2),X(:,3), ...
    12,[0.1 0.35 0.8],'filled');

hold on;

surf(Xp,Yp,Zp, ...
    'FaceColor',[0.9 0.3 0.2], ...
    'FaceAlpha',0.5, ...
    'EdgeColor','none');

plot3(mu(1),mu(2),mu(3), ...
    'ko','MarkerFaceColor','k','MarkerSize',7);

xlabel('x');
ylabel('y');
zlabel('z');

title('PCA: Original points and estimated plane');

legend('Original points','PCA plane','Centroid', ...
    'Location','best');

axis equal;
grid on;
box on;
view(45,25);

%% 9. Plot eigenvalues
figure('Color','w');

bar(lambda);

xlabel('Principal component');
ylabel('Eigenvalue');

title('PCA eigenvalues');

xticks(1:3);
xticklabels({'PC1','PC2','PC3'});

grid on;