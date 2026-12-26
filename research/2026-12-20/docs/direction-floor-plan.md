# What ordinary accuracy would a uniform high-label improvement require?

26 December 2026. This is a **theoretical feasibility and resource calculation**, designed after both earlier screens missed their gates and before computing these bounds. No new fits, fraction choices on an independent test, or replacements of the old methods. The calculation asks whether the information a new model would have to supply is realistic. It does not authorize a search over new directions.

## Quantity

Use the existing expanded CatBoost MAE forecast $b$ and each task's fixed high cutoff $T$. Let $d=(T-b)_+$. Consider forecasts $b+d u$ with $\rho\le u\le1$ for all inputs. Their high-label absolute loss falls by **at least** $\rho d$ on each high record, regardless of how large its magnitude is. An above-threshold baseline remains unchanged. This is a stronger, narrower goal than reducing average high error. Raising all under-threshold predictions can be expensive. The result does not cover arbitrary changes or guarantee fewer false alerts.

Compute, separately for all 29 previously examined cells, the fraction of the baseline high MAE due to the gap $d$ and the floor $\rho$ that would guarantee a 5% high MAE reduction over the strongest of the original references. Since the previous work introduced a 5% sensitivity, the floor must be derived from each observed high error and may exceed one. Include the tree-only version. The original criterion remains a strict reduction of any size.

## Costs and upper limits

1. Price the floor under the same recording frequencies. Calculate the largest floor allowed by the overall benchmark if the only input were the baseline with a **constant** fraction, and the largest if one could use the true label to choose every $u$. This last ceiling is physically unattainable and only rules out impossibilities.
2. Use the [proposed conversion theorem](direction-floor.md) to quantify the least **average** absolute error improvement, already available from a correction $V$ within the interval $[b,b+d]$, sufficient to guarantee the floor under every joint law compatible with the marginal normalized residual and that aggregate improvement. Record the result as a percentage of ordinary tree MAE. Give examples from the previously saved P274, P248, CRPS, P268, single and pooled forecasts projected to this interval, evaluated separately without optimizing a scale or selecting a replacement. A negative gain supplies no credit over keeping $b$. A failed guarantee does not imply an actual pair cannot help.
3. Also price the target in the most favorable information arrangement given the same marginal and an **oracle** value for this restricted decision family. This is a necessary condition on the oracle. It is not necessary for the achieved gain of an arbitrary suboptimal proposal. Keep the two meanings separate.
4. Reproduce extremal laws and the minimax decision independently using linear optimization on finite distributions. Include atoms at the cutoff and at zero, no useful signal, perfect information, tied medians, a coarse baseline that can be improved with a constant, and extreme weights. Check the action inequality against direct loss, the sharpness construction, root tolerances, nonnegativity and the ordering of every cost. Run the derivation through review before relying on it.

Inputs are exactly the old archives. No conclusions about real conditional distributions follow from the synthetic extremal laws. The intended output is a filter for which theoretical and data-collection question is worth a forward study.
