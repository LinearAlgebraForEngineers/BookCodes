# Block m u l t i p l i c a t i o n example in python
import numpy as np
A1 = np . array ([[1 , 2 , 3] ,[7 , 8 , 9]])
A2 = np . array ([[4] ,[10]])
A3 = np . array ([[5 , 6] , [11 , 12]])
B1 = np . array ([[13 , 14 , 15]])
B2 = np . array ([[16]])
C = np . array ([17 , 18])
A = np . block ([[ A1 , A2 , A3 ] ,[ B1 , B2 , C ]])
D1 = np . array ([[1] ,[4] ,[7]])
D2 = np . array ([[10]])
E1 = np . array ([[2 , 3] ,[5 , 6] ,[8 , 9]])
E2 = np . array ([[11 , 12]])
F1 = np . array ([[13] ,[16]])
F2 = np . array ([[14 , 15] ,[17 , 18]])
D = np . block ([[ D1 , E1 ] ,[ D2 , E2 ] ,[ F1 , F2 ]])
Res1 = A @ D
Res2 = np . block ([[ A1 @ D1 + A2 @ D2 + A3 @ F1 ,\
A1 @ E1 + A2 @ E2 + A3 @ F2 ] ,\
[ B1 @ D1 + B2 @ D2 + C @ F1 , B1 @ E1 + B2 @ E2 + C @ F2 ]])
print ( " Res1 :\n " , Res1 )
print ( " Res2 :\n " , Res2 )
# Res1 :
# [[ 231 252 273]
# [ 537 594 651]
# [ 843 936 1029]]
# Res2 :
# [[ 231 252 273]
# [ 537 594 651]
# [ 843 936 1029]]