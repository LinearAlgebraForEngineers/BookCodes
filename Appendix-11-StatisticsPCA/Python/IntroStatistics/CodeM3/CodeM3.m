import sympy as sp

x, u = sp.symbols('x u', real=True)
sigma = sp.symbols('sigma', positive=True)

f = (1 / (sp.sqrt(2 * sp.pi) * sigma)
     * sp.exp(-(x - u)**2 / (2 * sigma**2)))

integral = sp.integrate(f, (x, u - 3*sigma, u + 3*sigma))
print(sp.N(integral))