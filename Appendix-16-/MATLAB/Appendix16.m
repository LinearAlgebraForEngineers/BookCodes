
clear; clc;

% Basis matrix
E = [1 1;
     1 -1];

% Dual basis: rows of inv(E)
Edual = inv(E);

disp('Dual basis matrix:');
disp(Edual);

% Vector coordinates
x = [3; 1];
coords = Edual*x;

disp('Coordinates of x in the chosen basis:');
disp(coords);

% Bilinear form
A = [2 1;
     1 3];

y = [2; -1];
Bxy = x'*A*y;

disp('B(x,y):');
disp(Bxy);

% Kronecker product
K = kron(E,E);

disp('Kronecker product E kron E:');
disp(K);
