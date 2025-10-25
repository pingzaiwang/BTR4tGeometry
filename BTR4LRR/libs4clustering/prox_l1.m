function x = prox_l1(b, lambda)
x= sign(b).*max(0,abs(b)-lambda);
end