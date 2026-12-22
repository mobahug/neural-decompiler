"""Cross-check every comparable position with the native full-sequence modules."""
import numpy as np
import torch
import transformers

from common import MODELS, arrays, finish, start, verify
from corpus import cache
from reference import Reference, load, predict
from route_defs import SETS, audit_rows, index, verify_audit
from twins import dataset as attested


class NativeRoute(Reference):
    """Use native attention with individual K and V ranges replaced pre-rotation."""
    def keys_values(self, layer):
        def replace(module, inputs, outputs):
            y = outputs.clone()
            b, t, _ = y.shape
            if self.model == "pythia":
                slots = y.view(b, t, 16, 3, 64)
            else:
                slots = y.view(b, t, 3, 16, 64).transpose(2, 3)
            # Original and donor occupy rows 0 and 1. The first intervention
            # (2) is untouched. Attention handles softmax and all positional terms.
            for variant, (keys, values) in enumerate(self.moves, 2):
                for stream, positions in ((1, keys), (2, values)):
                    if positions:
                        slots[variant, positions, :, stream] = slots[1, positions, :, stream]
            return y
        return replace

    def mixtures(self, layer):
        def restore(module, inputs):
            z = inputs[0].clone()
            z[2:, :-1] = z[0, :-1].clone()
            return (z,)
        return restore

    def contrasts(self, row):
        token = row["models"][self.model]
        subject = token["ends"][row["subject"]]
        successor = subject+1
        earlier = list(range(len(token["ids"])-1))
        pair = [subject, successor]
        groups = [[], earlier, [subject], [successor],
                  [p for p in earlier if p not in pair],
                  [p for p in earlier if p != successor]]
        self.moves = [(g, g) for g in groups]+[(pair, []), ([], pair)]
        for p in earlier[successor:]:
            self.moves.append(([subject, p], [subject, p]))
        ids = torch.tensor(token["ids"])[None].repeat(2+len(self.moves), 1)
        ids[1, subject] = token["replacement"]
        scores, _ = predict(self.net, self.readout, ids)
        np.testing.assert_allclose(scores[:2], scores[2:4], rtol=0, atol=.005)
        return scores[2:]


@torch.no_grad()
def main():
    info, t = start("route-reference", ["reference.py", "route-plan.md", "route_defs.py",
        "route_reference.py", "twins.py", "cross_inputs.py", "corpus.py", "proposals.py",
        "calibration.py", "index.json", "twins-index.json", "routes.json", "routes.npz", "hf-pin.json"])
    info["transformers"] = transformers.__version__
    verify("routes")
    observed = arrays("routes.npz")
    rows = dict(main=cache()["rows"], twins=attested()["rows"])
    scores, errors = {}, {}
    for model in MODELS:
        ref = NativeRoute(model, *load(model), {})
        for tag in SETS:
            for i in audit_rows(tag, rows[tag]):
                scores[tag+"_"+model+"_"+str(i)] = ref.contrasts(rows[tag][i])
            print(model, tag)
        ref.close()
        del ref
    for tag in SETS:
        errors.update(verify_audit(tag, index(tag), observed, scores))
    finish("route-reference", info, t, scores, checks=errors)
    print("Maximum independent discrepancy", max(errors.values()))


if __name__ == "__main__":
    main()
