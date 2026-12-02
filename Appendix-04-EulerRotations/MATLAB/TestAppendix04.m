clear ; clc ; close all ;
alpha = pi /4; beta = pi /8; gamma = - pi /3;
R = Re1 ( alpha ) * Re2 ( beta ) * Re3 ( gamma ) ;
disp ( R ) ;
disp ( strcat ( ' det ( R ) = ' , num2str ( det ( R ) ) ) ) ;
disp ( strcat ( ' norms of col1 = ' , num2str ( norm ( R (: , 1) ) ) ) ) ;
disp ( strcat ( ' norms of col2 = ' , num2str ( norm ( R (: , 2) ) ) ) ) ;
disp ( strcat ( ' norms of col3 = ' , num2str ( norm ( R (: , 3) ) ) ) ) ;
disp ( strcat ( ' norms of row1 = ' , num2str ( norm ( R (1 , :) ) ) ) ) ;
disp ( strcat ( ' norms of row2 = ' , num2str ( norm ( R (2 , :) ) ) ) ) ;
disp ( strcat ( ' norms of row3 = ' , num2str ( norm ( R (3 , :) ) ) ) ) ;
disp ( strcat ( ' dot product col1 , col2 = ' ,...
    num2str ( dot ( R (: , 1) , R (: , 2) ) ) ) ) ;
disp ( strcat ( ' dot product col1 , col3 = ' ,...
    num2str ( dot ( R (: , 1) , R (: , 3) ) ) ) ) ;
disp ( strcat ( ' dot product col2 , col3 = ' ,...
    num2str ( dot ( R (: , 2) , R (: , 3) ) ) ) ) ;
disp ( strcat ( ' dot product row1 , row2 = ' ,...
    num2str ( dot ( R (1 , :) , R (2 , :) ) ) ) ) ;
disp ( strcat ( ' dot product row1 , row3 = ' ,...
    num2str ( dot ( R (1 , :) , R (3 , :) ) ) ) ) ;
disp ( strcat ( ' dot product row2 , row3 = ' ,...
    num2str ( dot ( R (2 , :) , R (3 , :) ) ) ) ) ;
% %
function R = Re1 (alpha)
R = [1, 0, 0; 0, cos(alpha), -sin(alpha); 0, sin(alpha), cos(alpha)];
end
function R = Re2 (beta)
R = [cos(beta), 0, sin(beta); 0, 1, 0; -sin(beta), 0, cos(beta)];
end
function R = Re3 (gamma)
R = [cos( gamma) , -sin(gamma) , 0; sin(gamma) , cos(gamma), 0; 0, 0, 1];
end
% % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % % %
% 0.4619 0.8001 0.3827
% -0.4771 0.5879 -0.6533
% -0.7477 0.1192 0.6533
% det ( R ) =1
% norms of col1 =1
% norms of col2 =1
% norms of col3 =1
% norms of row1 =1
% norms of row2 =1
% norms of row3 =1
% dot product col1 , col2 = -5.5511 e -17
% dot product col1 , col3 =5.5511 e -17
% dot product col2 , col3 =5.5511 e -17
% dot product row1 , row2 = -1.1102 e -16
% dot product row1 , row3 = -5.5511 e -17
% dot product row2 , row3 =1.1102 e -16