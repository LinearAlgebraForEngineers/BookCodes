syms x u
syms sigma positive

double(int((1/(sqrt(2*pi)*sigma))*exp(-(x-u)^2/(2*sigma^2)), ...
    x, u-3*sigma, u+3*sigma))