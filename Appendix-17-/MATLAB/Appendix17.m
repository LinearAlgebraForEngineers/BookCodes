
% Cubic Bezier curve
% Chapter 17: Interpolation, Bezier, Hermite, Catmull-Rom and Splines

clear;
clc;
close all;

% Control points
P0 = [0; 0];
P1 = [1; 2];
P2 = [3; 2];
P3 = [4; 0];

% Parameter values
t = linspace(0,1,200);

% Cubic Bezier curve
B = (1-t).^3 .* P0 ...
    + 3*(1-t).^2 .* t .* P1 ...
    + 3*(1-t) .* t.^2 .* P2 ...
    + t.^3 .* P3;

% Plot Bezier curve and control polygon
figure;

plot(B(1,:),B(2,:),'LineWidth',2);
hold on;

plot([P0(1) P1(1) P2(1) P3(1)], ...
     [P0(2) P1(2) P2(2) P3(2)],'o--');

axis equal;
grid on;

xlabel('x');
ylabel('y');
legend('Bezier curve','Control polygon');
title('Cubic Bezier Curve');
