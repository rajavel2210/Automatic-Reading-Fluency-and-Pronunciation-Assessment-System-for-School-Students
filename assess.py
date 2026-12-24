"""Compare what was read with what should have been read."""
import re

PAUSE = 0.8      # seconds of silence counted as a long pause
UNCLEAR = 0.5    # recogniser confidence below this is flagged


def clean(word):
    return re.sub(r"[^\w']", "", word.lower().replace("’", "'"))


def align(ref, hyp):
    """Word-level edit distance. Returns (status, ref_index, hyp_index)."""
    n, m = len(ref), len(hyp)
    d = [[i + j if i == 0 or j == 0 else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i-1][j-1] + 1.5 * (ref[i-1] != hyp[j-1]),
                          d[i-1][j] + 1, d[i][j-1] + 1)
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i-1][j-1] + 1.5 * (ref[i-1] != hyp[j-1]):
            ops.append(("correct" if ref[i-1] == hyp[j-1] else "wrong", i-1, j-1))
            i, j = i-1, j-1
        elif i and d[i][j] == d[i-1][j] + 1:
            ops.append(("skipped", i-1, None))
            i -= 1
        else:
            ops.append(("extra", None, j-1))
            j -= 1
    return ops[::-1]


def assess(passage, spoken):
    """spoken: list of dicts with word, start, end, prob."""
    shown = [w for w in passage.split() if clean(w)]
    spoken = [s for s in spoken if clean(s["word"])]
    words, extras = [], []
    for status, i, j in align([clean(w) for w in shown], [clean(s["word"]) for s in spoken]):
        if status == "extra":
            extras.append(spoken[j]["word"].strip())
            continue
        heard = spoken[j]["word"].strip() if j is not None else ""
        if status == "correct" and spoken[j]["prob"] < UNCLEAR:
            status = "unclear"
        words.append({"word": shown[i], "status": status, "heard": heard,
                      "start": spoken[j]["start"] if j is not None else None,
                      "end": spoken[j]["end"] if j is not None else None})
    correct = sum(w["status"] in ("correct", "unclear") for w in words)
    seconds = spoken[-1]["end"] - spoken[0]["start"] if spoken else 0
    pauses = sum(b["start"] - a["end"] >= PAUSE for a, b in zip(spoken, spoken[1:]))
    return {
        "words": words,
        "extras": extras,
        "accuracy": round(100 * correct / len(shown), 1) if shown else 0,
        "wcpm": round(correct * 60 / seconds) if seconds > 0 else 0,
        "pauses": pauses,
    }


def feedback(r):
    tips = []
    missed = [w["word"].strip(".,!?;:") for w in r["words"] if w["status"] in ("wrong", "skipped")]
    unclear = [w["word"].strip(".,!?;:") for w in r["words"] if w["status"] == "unclear"]
    if missed:
        tips.append("Practise these words: " + ", ".join(missed[:8]))
    if unclear:
        tips.append("Say these more clearly: " + ", ".join(unclear[:8]))
    if r["pauses"] > 2:
        tips.append("Read the passage again to reduce long pauses.")
    if r["extras"]:
        tips.append("Follow the text closely and avoid adding or repeating words.")
    return tips or ["Well read. Try a harder passage next."]
