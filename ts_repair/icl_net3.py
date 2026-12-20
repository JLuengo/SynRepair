"""Compute rolling-median deviations and pass the augmented features through a dilated convolutional
detector.
Usage: import icl_net3"""
import torch

import icl_net as V1
import icl_net2 as N2

NF3 = N2.NF2 + 2
comp, decomp = V1.comp, V1.decomp
batch3 = N2.batch2
interp_mask = N2.interp_mask


def features3(x, m1=None):
    f, anchor, s = N2.features2(x, m1)
    rm = V1.rolling_median(x, 101)
    r5 = V1.rolling_median(x, 5)
    extra = torch.stack([comp((x - rm) / s), comp((x - r5) / s)], 1)
    return torch.cat([f, extra], 1), anchor, s


class RepairNet3(N2.RepairNet2):
    def __init__(self, c=128, stacks=2, max_pow=10):
        super().__init__(c=c, stacks=stacks, max_pow=max_pow)
        self.inp = torch.nn.Conv1d(NF3, c, 1)
