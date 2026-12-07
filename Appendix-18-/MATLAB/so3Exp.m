
function R = so3Exp(phi)

theta = norm(phi);

if theta < 1e-8
    A = 1 - theta^2/6 + theta^4/120;
    B = 1/2 - theta^2/24 + theta^4/720;
else
    A = sin(theta)/theta;
    B = (1-cos(theta))/theta^2;
end

Omega = [    0      -phi(3)   phi(2);
          phi(3)       0     -phi(1);
         -phi(2)    phi(1)      0   ];

R = eye(3) + A*Omega + B*Omega^2;

end
