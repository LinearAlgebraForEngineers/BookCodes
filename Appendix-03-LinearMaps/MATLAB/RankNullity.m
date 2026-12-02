clear ; clc ;
% Matrix A r e p r e s e n t i n g the linear t r a n s f o r m a t i o n f : R ^3 -> R ^4
A = [1 2 1;
    2 4 1;
    3 6 1;
    4 8 2];
% Rank of A
r = rank ( A ) ;
fprintf ( ' rank ( A ) = %d\n ' , r ) ;
% Compute the kernel ( null space )
% MATLAB returns an o r t h o n o r m a l basis for null ( A )
K = null ( A ) ;
disp ( 'A basis for the kernel of A is : ')
disp ( K )
% Verify rank - nullity theorem
n = size (A , 2) ; % dimension of the domain ( R ^3 -> dim ( V ) =3)
fprintf ( ' Dimension of domain = %d\n ' , n ) ;
fprintf ( ' rank ( A ) + nullity ( A ) = %d + %d = %d\n ' , r , size (K ,2) , r + size (K ,2) ) ;
% % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % %
% rank ( A ) = 2
% A basis for the kernel of A is :
% 0.8944
% -0.4472
% 0

% Dimension of domain = 3
% rank ( A ) + nullity ( A ) = 2 + 1 = 3