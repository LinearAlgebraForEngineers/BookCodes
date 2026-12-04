x = randn(50000,1);
y = randn(50000,1);

edges = linspace(-4,4,51);      % 50 bins
ar = histcounts2(x,y,edges,edges);

centers = (edges(1:end-1) + edges(2:end)) / 2;
[X,Y] = meshgrid(centers,centers);

figure(1);
surfc(X,Y,ar')
xlabel('X');
ylabel('Y');
zlabel('Counts');

figure(2);
contour(X,Y,ar')