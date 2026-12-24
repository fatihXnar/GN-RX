"""Placeholders: training here never evaluates; eval_ssn_ksdd2.py computes the metrics of the paper."""


class _Unused:
    def __init__(self, *a, **k):
        raise NotImplementedError("anomalib shim: metrics are computed by eval_ssn_ksdd2.py")


AUROC = AUPRO = _Unused
