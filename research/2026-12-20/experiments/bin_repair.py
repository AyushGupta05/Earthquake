"""Boundary handling when every bin would vanish on the fixed float16 export grid."""
import torch


def exportable(prob, left, end):
    """Only for empty exports, put omitted lower/upper tails in their adjacent bins.

    prob is an averaged *untruncated* CDF difference on the requested grid.
    left and end are the matching CDF values at its first and last edge.
    Exactly half the minimum subnormal rounds to zero with ties-to-even.
    Nonfinite and inconsistent quantities propagate to the caller's hard check.
    """
    if prob.ndim!=2 or prob.shape[1]<2 or left.shape!=prob.shape[:1] or end.shape!=left.shape:
        raise ValueError("Need two CDF endpoints per histogram")
    largest = prob.amax(1)
    empty = largest<=2.**-25
    within = end<=1.+1.e-6
    # A float32 sum of normalized mixture weights can exceed one by a
    # few ulps. Allow this only on a flat, fully lower-saturated CDF.
    if left.dtype == end.dtype == prob.dtype == torch.float32:
        saturated = (left == end) & (left >= 1.) & (largest == 0.)
        within = within | (saturated & (end <= 1.+16*torch.finfo(torch.float32).eps))
    valid = ((end>=left-1.e-6)&(left>=-1.e-6)&within
             &((end-left).abs()<=1.e-5)&(prob.amin(1)>=0))
    result = prob.clone()
    result[:,0] += torch.where(empty,left.clamp(0.,1.),0.)
    result[:,-1] += torch.where(empty,(1.-end).clamp(0.,1.),0.)
    return torch.where((empty&~valid)[:,None],torch.full_like(prob,float("nan")),result)
