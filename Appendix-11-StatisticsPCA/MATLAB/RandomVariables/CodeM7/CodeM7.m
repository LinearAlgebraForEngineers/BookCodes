u1 = 5;
u2 = -2;

sigma1 = 10;
sigma2 = 20;
corr = 0.5;

x = randn(100000,1);
y = randn(100000,1);

z1 = sigma1*x + u1;
z2 = sigma2*(corr*x + sqrt(1-corr^2)*y) + u2;

nbins = 50;

edges1 = linspace(min(z1), max(z1), nbins+1);
edges2 = linspace(min(z2), max(z2), nbins+1);

ar = histcounts2(z1, z2, edges1, edges2);

Xc = (edges1(1:end-1) + edges1(2:end)) / 2;
Yc = (edges2(1:end-1) + edges2(2:end)) / 2;
[X, Y] = meshgrid(Xc, Yc);

figure(1);
surfc(X, Y, ar')

figure(2);
contour(X, Y, ar')