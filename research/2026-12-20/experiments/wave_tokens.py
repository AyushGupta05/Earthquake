"""Short-time invariant motion tokens shared across the neural comparisons."""
import numpy as np

from experiments import wave_features as wf

NAMES = ("velocity_rms", "velocity_crest", "purity", "volume", "lag_1", "lag_4",
         "alignment", "displacement_rms", "difference_rms", "growth")


def tokens(x, acc):
    velocity, disp, diff = wf.motion_fields(x, acc)
    count = velocity.shape[2] // 10
    stats, gram, energy, total = wf.block_stats(velocity, count, (1, 4))
    prod = np.einsum("nijk,nijk->ni", gram[:, :-1], gram[:, 1:])
    similarity = wf.ratio(prod, np.sqrt(stats[2][:, :-1] * stats[2][:, 1:]))
    stats.append(np.pad(similarity, ((0, 0), (1, 0))))
    for block in (disp, diff):
        field = block.reshape(len(x), 3, count, 10)
        power = np.einsum("ncit,ncit->ni", field, field)
        stats.append(wf.log_power(wf.ratio(count * power, total[:, None])))
    # Cumulative share of energy reached by each patch end.
    stats.append(wf.ratio(energy.reshape(len(x), count, 10).sum(2).cumsum(1), total[:, None]))
    result = np.stack(stats, axis=-1).astype("f4")
    result[total == 0] = 0.
    if result.shape != (len(x), count, len(NAMES)) or not np.isfinite(result).all():
        raise ArithmeticError("Incorrect temporal features")
    return result
