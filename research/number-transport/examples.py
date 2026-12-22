"""Export one readable row per evaluation prefix, with actual measured contrasts."""
import csv
from io import StringIO
import sys

from contracts import HERE, TEST, load_npz, read
from integrate import NAMES, all_frames
from matched import MATCH


def render():
    frames, data = all_frames(), load_npz("integrated.npz")
    decoder = read("integrated.json")["pieces"]
    primary, matched, final = [load_npz(f+".npz") for f in ("window-edits", "matched-edits", "solo-measure")]
    stream = StringIO()
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(["frame", "row", "triple_index", "rotation", "number_mask", "prefix",
                  "intended_subject", "selected_word", "model_verb", "rule_verb",
                  "attention_noun", "attention_successor", "original", "flipped_subject",
                  "whole_head_inputs", "sum_edit", "constant_edit", "two_coefficient_edit"])
    for name in NAMES:
        g = frames[name]
        j = g["controller"]
        base, selected = data[name+"_c"], data[name+"_selection"]
        target = (primary[name][:, 5] if name in TEST else matched[name][:, j, 0] if name in MATCH
                  else final[name][:, 0])
        for i, ids in enumerate(g["tokens"]):
            words = [decoder[str(t)] for t in ids]
            noun = words[g["positions"][j]].strip()
            index, plural = selected[i]
            form, choice, a, b = "", "", "", ""
            if index >= 0:
                form = "are" if plural else "is"
                choice = words[index].strip()
                a, b = [f"{v:.7f}" for v in data[name+"_row"][i, index:index+2]]
            scores = [base[i], base[i ^ (1 << j)], target[i], *data[name+"_y"][i, :3]]
            f, rot = divmod(i//8, g["rotations"])
            out.writerow([name, i, f, rot, i%8, "".join(words), noun, choice,
                          "is" if base[i] > 0 else "are", form, a, b, *[f"{v:.6f}" for v in scores]])
    return stream.getvalue()


if __name__ == "__main__":
    path = HERE/"examples.csv"
    text = render()
    if sys.argv[1:] == ["--check"]:
        if path.read_text(encoding="utf-8") != text:
            raise ValueError("CSV differs from the original arrays")
    else:
        with path.open("x", encoding="utf-8", newline="") as stream:
            stream.write(text)
    print("Evaluation prefixes", text.count("\n")-1)
