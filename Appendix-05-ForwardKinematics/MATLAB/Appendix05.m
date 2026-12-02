clear; clc; close all;
nLink = 6;
Ti = cell( nLink ,1) ;
Ti {1} = eye(4) ; % base to first link
Ti {2} = [1 ,0 ,0 ,0;0 ,0 ,1 ,0;0 , -1 ,0 ,290;0 ,0 ,0 ,1];
Ti {3} = [1 ,0 ,0 ,0;0 ,1 ,0 , -270;0 ,0 ,1 ,0;0 ,0 ,0 ,1];
Ti {4} = [0 ,0 ,1 ,0;1 ,0 ,0 , -70;0 ,1 ,0 ,0;0 ,0 ,0 ,1];
Ti {5} = [1 ,0 ,0 ,0;0 ,0 ,1 ,0;0 , -1 ,0 ,302;0 ,0 ,0 ,1];
Ti {6} = [1 ,0 ,0 ,0;0 ,0 , -1 , -72;0 ,1 ,0 ,0;0 ,0 ,0 ,1];
T6_f = eye(4) ; % last link to flange
theta = [ -10 , -20 , -30 , -30 ,50 , -50] * pi / 180;
T = FKin( theta , Ti , T6_f , nLink ) ;
display( T ) ;
Rx = -85.94 * pi / 180;
Ry = 21.16 * pi / 180;
Rz = -121.11 * pi / 180;
disp( Re3( Rz ) * Re2( Ry ) * Re1( Rx ) ) ;
% %
function T = FKin( theta , Ti , T6_f , nLink )
T = eye(4) ;
for i = 1: nLink
    T = T * Ti { i } * [ Re3( theta( i ) ) ,[0;0;0]; 0 0 0 1];
end
T = T * T6_f ;
end
% %
function R = Re1( alpha )
R = [1 , 0 , 0; 0 , cos( alpha ) , - sin( alpha ) ; 0 , sin( alpha ) , cos( alpha ) ];
end
function R = Re2( beta )
R = [ cos( beta ) , 0 , sin( beta ) ; 0 , 1 , 0; - sin( beta ) , 0 , cos( beta ) ];
end
function R = Re3( gamma )
R = [ cos( gamma ) , - sin( gamma ) , 0; sin( gamma ) , cos( gamma ) , 0; 0 , 0 , 1];
end
% % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % %
% T =
% -0.4818 0.2466 0.8409 107.9645
% -0.7985 0.2718 -0.5372 -47.0401
% -0.3610 -0.9302 0.0660 824.8074
% 0 0 0 1.0000
% -0.4818 0.2467 0.8408
% -0.7985 0.2717 -0.5373
% -0.3610 -0.9302 0.0660