"""Look up a saved prediction. Source text stays in the optional local token cache."""
import argparse
import csv

from common import HERE, LOCAL, MODELS, settings, read


def lookup(dataset, number, show_text=False):
    with (HERE/"observations.csv").open("r", encoding="utf-8", newline="") as f:
        row = next((r for r in csv.DictReader(f) if r["dataset"] == dataset and int(r["row"]) == number), None)
    if row is None:
        raise ValueError("unknown row")
    print(dataset, number, row["source"], row["prefix_id"], "expected", "is" if row["number"] == "sg" else "are")
    if show_text:
        from corpus import cache, codecs
        from twins import dataset as twins
        from challenge import dataset as challenge
        source = {"main": cache, "twins": twins, "challenge": challenge}[dataset]()["rows"][number]
        assert source["prefix"] == row["prefix_id"]
        ids = source["models"]["pythia"]
        codec = codecs(LOCAL)["pythia"]
        j = ids["ends"][source["subject"]]
        print(codec.decode(ids["ids"]))
        if row["paired"] == "1":
            alt = ids["ids"].copy()
            alt[j] = ids["replacement"]
            print(codec.decode(alt))
    for m in MODELS:
        print(m, "is minus are", round(float(row[m+"_c"]), 4), "correct", bool(int(row[m+"_correct"])))
        if dataset != "challenge":
            for k in settings(m):
                print(" ", k, "noun choice", row[k+"_pick_window"], "intended", row["subject"],
                      "surface token", row[k+"_parser_token"])
                if row["paired"] == "1":
                    print("   ", "head swap / scalar / paired projection",
                          *[round(float(row[k+"_d_"+label]), 5) for label in ("whole", "sum", "projection")])
        if row["paired"] == "1":
            print("  full / subject / subject + next / subject + last",
                  *[round(float(row[m+"_"+suffix]), 4) for suffix in ("F", "all_subject", "all_pair", "all_last")])
            if dataset == "challenge":
                print("  subject + preposition", round(float(row[m+"_all_preposition"]), 4))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dataset", choices=("main", "twins", "challenge"))
    p.add_argument("row", type=int)
    p.add_argument("--text", action="store_true", help="decode the private, locally rebuilt inputs")
    a = p.parse_args()
    lookup(a.dataset, a.row, a.text)
