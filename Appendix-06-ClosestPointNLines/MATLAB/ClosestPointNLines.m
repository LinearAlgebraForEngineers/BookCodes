clear ; clc ; close all ;
% Example point closest to n lines :
v = zeros(2 , 4) ;
v(: , 1) = [1; 2];
v(: , 2) = [1; 0];
v(: , 3) = [1; 2.5];
v(: , 4) = [1; 0.1];
pi = zeros(2 , 4) ;
pi(: , 1) = [0.6; 1.7];
pi(: , 2) = [0; 2];
pi(: , 3) = [ -1.8; 1.5];
pi(: , 4) = [0; 1.5];
% Plot the lines
figure(1) ; hold on ; axis equal ;
for i = 1: size(v , 2)
    v(: , i ) = v(: , i ) / norm( v(: , i ) ) ;
    ri = pi(: , i ) +( -2:0.1:2) .* v(: , i ) ;
    plot( ri(1 ,:) , ri(2 ,:) ,'r -') ;
end
[ P_intersect , distances ] = lineIntersect3D( pi , v ) ;
plot( P_intersect(1) , P_intersect(2) ,'k .') ;
plot( P_intersect(1) , P_intersect(2) ,' ko') ;
display( P_intersect ) ;
display( distances ) ;
%% % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % %
function [ P_intersect , distances ] = lineIntersect3D( pi , vi )
% Find i n t e r s e c t i o n point of lines in 3 D space , in the least squares sense .
dimension = size( pi , 1) ;
nPoints = size( pi , 2) ; % number of points
A = vi * vi' - nPoints * eye( dimension ) ;
B = sum( vi *( vi' .* pi') , 2) - sum( pi , 2) ;
P_intersect = pinv( A ) * B ;
if nargout >1
    distances = zeros( nPoints ,1) ;
    for i =1: nPoints
        ui =( P_intersect - pi(: , i ) )' * vi(: , i ) ;
        distances( i ) = norm(( P_intersect - pi(: , i ) ) - ui * vi(: , i ) ) ;
    end
end
end