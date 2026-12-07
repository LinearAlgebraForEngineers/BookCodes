
function phi = so3Log(R)

c = (trace(R)-1)/2;
c = min(1,max(-1,c));

theta = acos(c);

if theta < 1e-8
    S = 0.5*(R-R');
    phi = [S(3,2); S(1,3); S(2,1)];

elseif abs(pi-theta) < 1e-6
    % Near pi, use a robust axis-extraction procedure.
    [V,D] = eig((R+eye(3))/2);
    [~,idx] = max(real(diag(D)));
    u = real(V(:,idx));
    u = u/norm(u);
    phi = theta*u;

else
    S = theta/(2*sin(theta))*(R-R');
    phi = [S(3,2); S(1,3); S(2,1)];
end

end
