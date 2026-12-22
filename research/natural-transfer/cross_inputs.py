"""Sample and align audit contrasts without importing either inference engine."""
import numpy as np

from common import MODELS, check, settings
from proposals import ACROSS, EDIT, details


def sample(rows):
    pairs, plain = [], []
    for group in ("ewt", "gum", "wiki"):
        for pl in (0, 1):
            for flag, block in ((True, pairs), (False, plain)):
                if group == "wiki" and not flag:
                    continue
                chosen = [i for i, r in enumerate(rows)
                          if r["group"] == group and r["labels"][r["subject"]] == pl and r["paired"] == flag][:2]
                if len(chosen) != 2:
                    raise ValueError((group, pl, flag))
                block.extend(chosen)
    return pairs, plain


def names(m):
    return ["recipient", "donor"]+["all_"+k for k in ACROSS]+[
        name+"_"+k for name in settings(m) for k in EDIT]


def compare(rows, prior, measured, reference):
    pairs, plain = sample(rows)
    ix, _ = details(rows)
    order = np.searchsorted(ix, pairs)
    np.testing.assert_array_equal(ix[order], pairs)
    diff = {}
    for model in MODELS:
        expected = np.column_stack([prior[model+"_c"][pairs], prior[model+"_donor"][order],
                                    measured[model+"_across"][order],
                                    *[measured[k+"_edit"][order] for k in settings(model)]])
        err = check(expected, reference[model+"_paired"], model)
        plain_err = check(prior[model+"_c"][plain], reference[model+"_plain"], model+"_plain")
        diff[model] = dict(paired=err, plain=plain_err)
        for setting in settings(model):
            att = prior[setting+"_att"][pairs]
            diff[setting+"_att"] = check(att, reference[setting+"_att"], setting+"_att")
            diff[setting+"_q"] = check(prior[setting+"_q"][order], reference[setting+"_q"], setting+"_q")
        diff[model+"_average"] = check(prior[model+"_average"][pairs], reference[model+"_average"], "average")
    return diff
