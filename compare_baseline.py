# -*- coding: utf-8 -*-
"""
Results and Comparison: Nasik (char n-gram TF-IDF) vs baseline (word TF-IDF).
Run:  python compare_baseline.py
Same data, same metrics, same threshold-selection rule for both models.
The held-out set is only used for the final numbers, never to pick a threshold.
"""
from baseline import WordTfidfRetriever, CharNgramRetriever, rank, choose_threshold
from evaluate_nasik import RETRIEVAL_TESTS, HELD_RETRIEVAL_TESTS
from ood_sets import DEV_OOD, HELD_OOD


def evaluate(retriever, tests, ood, tau):
    n = len(tests)
    top1 = hit3 = correct = wrong = none = 0
    for q, exp in tests:
        ids, sc = rank(retriever, q)
        top1 += ids[0] == exp
        hit3 += exp in ids[:3]
        if sc[0] < tau:
            none += 1
        elif ids[0] == exp:
            correct += 1
        else:
            wrong += 1
    answered = correct + wrong
    rejected = sum(rank(retriever, q)[1][0] < tau for q in ood)
    return dict(n=n, top1=top1 / n, hit3=hit3 / n, correct=correct, wrong=wrong, none=none,
                precision=(correct / answered if answered else float("nan")),
                ood_rejected=rejected, ood_n=len(ood))


def run(verbose=True):
    models = {"Baseline: word TF-IDF": WordTfidfRetriever(),
              "Nasik: char n-gram TF-IDF (2-4)": CharNgramRetriever()}
    out = {}
    for name, r in models.items():
        tau, top_ood = choose_threshold(r, DEV_OOD)
        out[name] = dict(
            tau=tau, highest_dev_ood=top_ood,
            dev=evaluate(r, RETRIEVAL_TESTS, DEV_OOD, tau),
            held=evaluate(r, HELD_RETRIEVAL_TESTS, HELD_OOD, tau))
    if verbose:
        for name, o in out.items():
            print("=" * 72)
            print(f"{name}\n  threshold = {o['tau']:.2f} (highest dev out-of-domain score = {o['highest_dev_ood']:.3f})")
            for split in ("dev", "held"):
                m = o[split]
                print(f"  [{split:>4}] Top-1 {m['top1']:.1%} | Hit@3 {m['hit3']:.1%} | "
                      f"correct {m['correct']}/{m['n']}, wrong {m['wrong']}/{m['n']}, no-answer {m['none']}/{m['n']} | "
                      f"precision {m['precision']:.1%} | OOD rejected {m['ood_rejected']}/{m['ood_n']}")
    return out


if __name__ == "__main__":
    run()
