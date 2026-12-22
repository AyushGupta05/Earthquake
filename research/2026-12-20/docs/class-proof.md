# A sharp continuous design for conditional class errors

[Statement and finite reduction](class-design.md) · [Numerical implementation](../experiments/class_design.py)

We prove the proposed bound for all prices $[0,1]$ with the [two-type reduction](class-design.md#a-reduction-to-at-most-two-signals). Measures here include their total multiplier. A design of mass C is divided by C to get the price distribution. All prices v and t refer to the conditional class weights.

## 1. Construct the measure

Put $g(v)=1-2v$. On $0\le x\le1/3$ solve the initial value problem backwards:
$$
 t(1/3)=0,\qquad
 \frac{dt}{dx}=\frac{(3-2t)x/g(t)-1}{8(1-t)}.
 \tag{1}
$$
The solution decreases in x except for zero derivative at $1/3$. To see this, run time in the direction of decreasing x. The numerator $1-(3-2t)x/g(t)$ for forward motion starts at zero and has strictly positive directional derivative at every zero along the solution. The solution stays nonnegative. Its speed is bounded by $1/(8(1-t))$, so $t-t^2/2\le1/24$ and $b=t(0)<.05$. Smoothness in this strip gives existence and uniqueness on the required interval.

Define a positive measure $\eta_*$ on $(0,b)$ by pushing $2x\,dx/g(t(x))$ forward through $t(x)$. Write $R=\int v\,d\eta_*(v)$. Then $\int g\,d\eta_*=1/9$ and $\eta_*((0,b))=1/9+2R$. Add an atom of size $11/9+R$ at zero, and denote the resulting left measure by $\xi_*$. Its total and its first complementary moment are
$$
 M_*=\int d\xi_*=4/3+3R,\qquad P_*=\int(1-v)\,d\xi_*=4/3+2R.
$$
Use the candidate
$$
 \nu_*=4\,dv+\xi_*+\operatorname{reflection}(\xi_*),\quad
 C_*=\nu_*([0,1])=20/3+6R .
 \tag{2}
$$
Reflection sends v to $1-v$. Numerically $b=0.02095493116$, $R=0.0003918269580$ and $C_*=6.6690176284$. Equations (1) and (2) define the exact constant.

## 2. Which mistakes can challenge this choice?

For a switch at r the uniform part alone gives integrated cost $2(r-t)^2$ per unit coefficient when the error is forced at t. The total mass of all switch coefficients is at most two. By Cauchy–Schwarz any combination consisting only of switches therefore satisfies the squared-regret requirement. A within-low mistake by itself is protected by the atom at zero, which exceeds one. The reflected argument covers within-high errors.

The remaining case uses a within-low mistake paired with a switch $0\le r<1/2$. The coefficients are $(1-2r)/(1-r)$ and $1/(1-r)$. If $r\le t$ both mistakes propagate left. On $[0,t]$ their sum is a function d of Lipschitz constant at most two with $d(0)\le1$. Integrating the derivative of its square using $(d^2)'=2dd'$ gives
$$
 d(t)^2\le d(0)+4\int_0^t d(v)\,dv.
$$
The design covers this. When $t<r$, the two mistakes propagate in opposite directions. The regret at t is $1-2t$. Multiplying the required inequality by $1-r$ gives the necessary and sufficient constraint for this pair:
$$
 (1-2r)\int_{[0,t]}(1-v)\,d\nu(v)
 +\int_{[t,r]}(r-v)\,d\nu(v)
 \ \ge\ (1-r)(1-2t)^2 .
 \tag{3}
$$
Both closed intervals count a price atom at t because both mistakes are made there. For t approaching zero from above, the second integral loses the atom at zero.

Subtract $4\,dv$ and write $\xi=\nu|_{[0,1/2)}-4\,dv|_{[0,1/2)}$. After division by $1-2r$, (3) becomes
$$
 \int_{[0,t]}(1-v)\,d\xi(v)
 +\frac{1}{1-2r}\int_{[t,r]}(r-v)\,d\xi(v)
 \ \ge\ 1+r-8t+4t^2 .
 \tag{4}
$$

## 3. Feasibility

Apply (4) to $\xi_*$. If $r\le b$, the endpoint atom alone suffices since $1+b<11/9$. For $r>b$, use the right limit at zero when $t=0$, which is more stringent. Set
$$
 B_*(t)=\int_{(t,b]} g(v)\,d\eta_*(v),\qquad
 R_*(t)=\int_{(t,b]} v\,d\eta_*(v),
$$
both zero at and beyond b. We have $B_*(t(x))=x^2$. Substituting the two moments into (4), its requirement on $P_*$ is
$$
 P_*\ \ge\
 3/2-8t+4t^2+\tfrac32 B_*(t)+2R_*(t)
 -\tfrac12\left(z+\frac{B_*(t)}{z}\right),\qquad z=1-2r .
 \tag{5}
$$
The strongest right side for $z>0$ replaces the last term by $-\sqrt{B_*(t)}$. For $0<t<b$ the maximizing z is precisely the inverse $x=x(t)$ from (1). It gives an admissible switch $r=(1-x)/2\ge1/3$.

The resulting expression is constant on $[0,b]$. Differentiating in x gives
$$
 -8(1-t)t'(x)+3x+\frac{4xt}{g(t)}-1=0
$$
by (1). At $t=0$ it equals $4/3+2R=P_*$. For $t>b$ the expression only decreases. This proves feasibility and exhibits equality along a continuum of adversarial pairs. A reflected argument proves the other side.

## 4. Lower bound for every measure

Take any feasible finite nonnegative measure $\nu$, including possibly singular parts. Use the same signed excess $\xi$ as above, let $M=\xi([0,1/2))$ and define
$$
 B(t)=\int_{(t,1/2)}g(v)\,d\xi(v),\qquad 0\le t<1/2 .
$$
**B is nonnegative.** Use both units on a single switch at 1/2 and change the prediction too early just after price t. In the limit the required integral is $\int_{(t,1/2)}(1-2v)d\nu(v)\ge(1-2t)^2$, with equality for base density 4. In particular, although $\xi$ may be signed, its weighted tails have a fixed sign.

Put $H(v)=B(v)/g(v)^2$. These functions are integrable on the left half. Indeed integrating the kernel against the total variation of $\xi$ gives $\int_0^{1/2}|H(v)|\,dv\le\int_{(0,1/2)}v\,d|\xi|(v)$ by Fubini. For $0\le t<r<1/2$ set $z=1-2r$. Taking the right limit in t in (4) if needed, the first term counts the atom at t and the second excludes it. The two terms can be written
$$
 \begin{aligned}
 \int_{[0,t]}(1-v)d\xi(v)
 &= M-\frac{1-t}{g(t)}B(t)-\int_0^t H(v)dv-2\int_t^{1/2}H(v)dv,\\
 \frac1z\int_{(t,r]}(r-v)d\xi(v)
 &=\bigg(\frac{1}{2z}-\frac{1}{2g(t)}\bigg)B(t)-\int_t^r H(v)dv.
 \end{aligned}
$$
For example the first identity subtracts $\int_{[0,t]}v\,d\xi$ and $\int_{(t,1/2)}d\xi$ from M. For the second, integrate the function $(r-v)/g(v)$ against $g(v)d\xi(v)$ using its derivative $-z/g(v)^2$. These identities also follow by checking individual point masses and applying Fubini.

For $0\le t<b$ take $z=x(t)$ and $r=(1-z)/2>b$. Since H is nonnegative, drop the resulting positive terms on $(b,1/2)$ in the lower bound for M. Set
$$
 c(t)=\frac{1}{2x(t)}-\frac{3-2t}{2g(t)},\qquad
 P=M-\int_0^b H(v)\,dv.
$$
Then
$$
 P\ \ge\ 3/2-x(t)/2-8t+4t^2-c(t)B(t)+2\int_t^b H(v)\,dv .
 \tag{6}
$$
By (1), $c(0)=0$ and $c(t)>0$ for $0<t<b$. For our candidate, $H_*=B_*/g^2$ vanishes beyond b, $\int_0^b H_*=R$, and (6) is equality. The integral of $1/(c g^2)$ is small despite the zero at t=0. Changing variables by (1),
$$
 I=\int_0^b\frac{dt}{c(t)g(t)^2}
  =\int_0^{1/3}\frac{x\,dx}{4(1-t(x))g(t(x))^2}<.02 .
$$

Write $\delta=P-P_*$ and $J(t)=\int_t^b(H-H_*)\,dv$. At zero (6) implies $\delta\ge 2J(0)$. Inside the interval subtraction gives
$$
 J'(t)+2k(t)J(t)\le k(t)\delta,\qquad k(t)=1/(c(t)g(t)^2)
$$
almost everywhere. Multiply by $\exp(2\int_0^t k)$ and integrate to b, where J vanishes. Thus $J(0)\ge-(e^{2I}-1)\delta/2$. A negative $\delta$ contradicts the inequality at zero. For nonnegative $\delta$,
$$
 M-M_*=\delta+J(0)\ge \tfrac12(3-e^{2I})\delta\ge0.
$$
The same argument on the right half forces at least the reflected mass. Any atom at 1/2 is extra. This proves (2) is optimal over all nonnegative measures with no smoothness assumption.

## 5. Uniqueness and the role of errors within classes

At equality we must have $\delta=J(0)=0$ on each side. The differential inequality with equal endpoints then implies $J=0$ throughout, so $H=H_*$ almost everywhere on $(0,b)$. The terms dropped in (6) have positive coefficients on $(b,1/2)$, forcing H to vanish almost everywhere there. Right continuity of the weighted tail gives $B=B_*$ everywhere on $[0,1/2)$. Since g is positive on that half, the measure on $(0,1/2)$ is identified and M fixes the atom at zero. Reflecting fixes the rest with no mass at the center.

If all low labels were exactly zero and all high labels exactly one, there would be only switches. Density 4 suffices with no atoms. The switch at 1/2 used in step 4 and the nonnegative weighted tails force mass at least 2 on each open half in that case. To see this directly integrate $B/g^2$ and use $B(0)\ge0$ to obtain $\int_{(0,1/2)}d\xi=B(0)+2\int_0^{1/2}H\ge0$. Thus **4** is the sharp constant for that special case. The extra cost in (2) arises from allowing physical errors inside each class. A binary event forecast omits these errors.
