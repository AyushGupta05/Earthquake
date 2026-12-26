# Does the shared-label calculation work?

[Design](protocol-259.md) · [Proof](event-transport.md) · [All checks](../results/event_transport/checks.csv) · [Independent solvers](../experiments/event_transport_checks.py)

In **259 of 4,096 synthetic cases**, the worst common-label change was strictly negative while independent labels would have given a strictly positive change. We used a $10^{-9}$ margin on each sign. Sharing one uncertain label reduced the worst difference by more than $10^{-9}$ in 2,162 examples. This estimates a frequency for the specified synthetic generator only. An earthquake benefit would require the method to learn useful changes using the common-label loss.

| Cross-check | Problems | Maximum discrepancy |
|---|---:|---:|
| Means and positive parts of projected targets | 4,096 | $2.23\times10^{-15}$ |
| Projection vs explicit maximum of paired MAE | 4,096 | $3.11\times10^{-15}$ |
| Achieved error at the label returned by projection | 4,096 | $8.89\times10^{-16}$ |
| Matching correction vs explicit maximum | 4,096 | $3.56\times10^{-15}$ |
| Pinball excess, projection and matching vs explicit maximum | 4,096 | $1.78\times10^{-15}$ |
| Integral network flow vs ordered mass sweep | 2,048 | $1.78\times10^{-15}$ |
| Coupling program vs explicit maximum, MAE | 512 | $2.00\times10^{-15}$ |
| Coupling program vs explicit maximum, pinball | 512 | $1.85\times10^{-9}$ |
| Multiple-reference bound vs unrestricted station program | 512 | $3.43\times10^{-9}$ |

Maxima are rounded upward. The independent programs use floating-point HiGHS, including its feasibility tolerances on the almost-point intervals. The midpoint in the multiple-reference calculation attained its bound to within $2.67\times10^{-15}$ by direct evaluation. The [unit tests](../tests/test_event_transport.py) also compare 250-station problems with the separate compiled event sweep from P257.

~~~sh
python -m experiments.event_transport_checks
python -m unittest discover -s tests -p 'test_event_transport.py'
~~~
