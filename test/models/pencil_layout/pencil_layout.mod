// Small linear model for the layout of the QZ pencil (LinearRationalExpectations test fixture):
// variables of every kind declared in mixed order: purely forward (x, f2), static (s1, s2),
// both lagged and led (b1, b2), purely backward (p1, p2)
var x s1 b1 p1 s2 b2 p2 f2;
varexo e1 e2;
model(linear);
x = 0.5*x(+1) + p1 + 0.2*b2;
s1 = x + 0.3*p1 - 0.1*f2;
b1 = 0.4*b1(-1) + 0.3*b1(+1) + 0.2*p1 + 0.1*s2 + e1;
p1 = 0.9*p1(-1) + 0.05*b2(-1) + e2;
s2 = b1 + b2 - s1;
b2 = 0.5*b2(-1) + 0.2*b2(+1) + 0.1*x + 0.05*p2;
p2 = 0.7*p2(-1) + 0.1*b1(-1) + 0.2*s1;
f2 = 0.6*f2(+1) + p2 + 0.3*b1(+1);
end;
shocks;
var e1; stderr 0.01;
var e2; stderr 0.02;
end;
steady;
stoch_simul(order=1, irf=0, noprint);
