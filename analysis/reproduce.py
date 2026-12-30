"""Reproduce every table, figure and number in the paper from the answer files in ../data.

Usage (from the repository root):
    pip install -r requirements.txt
    python analysis/reproduce.py

Writes to ./results:
    table_main_runs.csv            every planned test of the main runs (26 Qwen, 21 Gemma)
    table_model_comparison.csv     effects per model and Gemma minus Qwen
    table_not_in_video.csv         every planned test of the follow-up (18 per model)
    table_robustness.csv           every planned test of the robustness run (23 per model)
    share_kept.csv                 share of the projection kept under each variant
    key_numbers.md                 the other numbers quoted in the text
    fig1_projection.png ... fig4_robustness.png

Statistics: exact McNemar test on the clips whose label changed, 95% CIs from a cluster
bootstrap over the 24 actors (10,000 resamples, numpy seed 0), Holm correction within each
model's family of tests. Runs in about a minute on a laptop.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "results"
OUT.mkdir(exist_ok=True)

MOODS = ["sad", "angry", "happy"]
TRUE = ["neutral", "calm", "happy", "sad", "angry", "fearful", "disgust", "surprised"]
QN, GN = "Qwen2.5-Omni-7B", "Gemma 4 E4B"
HF = {"Qwen/Qwen2.5-Omni-7B": QN, "google/gemma-4-E4B-it": GN}


# ----------------------------------------------------------------------------- helpers
def load(name):
    d = pd.read_csv(DATA / name, dtype={"actor": str}, keep_default_na=False)
    d["file"] = d["clip"].str.split("/").str[-1]
    return d


def wide(d):
    """One row per clip, one column per condition (the scored answer), plus actor and true emotion."""
    w = d.pivot(index="file", columns="condition", values="answer")
    return w.join(d.drop_duplicates("file").set_index("file")[["actor", "true"]]).sort_index()


def per_actor(x, w, actors):
    return x.groupby(w["actor"]).sum().reindex(actors, fill_value=0).to_numpy(float)


def ci(num, den, boot):
    return np.percentile(num[boot].sum(1) / den[boot].sum(1), [2.5, 97.5])


def mcnemar(a, b):
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    p = 1.0 if n10 + n01 == 0 else binomtest(min(n10, n01), n10 + n01, 0.5).pvalue
    return n10, n01, p


def holm(p):
    p = np.asarray(p, float)
    order, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        out[i] = run
    return out


def fmt_p(p):
    return "<0.0001" if p < 1e-4 else f"{float(f'{p:.2g}'):g}"


def run_tests(w, plan, actors, boot, acc_pairs=()):
    """plan: (name, cond_a template, cond_b template, moods). Each test compares the share of clips
    NOT showing mood m that are labelled m under condition a and under condition b (same clips)."""
    rows = []
    for name, ta, tb, moods in plan:
        for m in moods:
            a, b = ta.format(m=m), tb.format(m=m)
            if a not in w or b not in w:
                continue
            s = w[w["true"] != m]
            A, B = s[a] == m, s[b] == m
            n10, n01, p = mcnemar(A, B)
            lo, hi = ci(per_actor(A.astype(int) - B.astype(int), s, actors), per_actor(pd.Series(1, s.index), s, actors), boot)
            rows.append(dict(test=name, mood=m, cond_a=a, cond_b=b, n_clips=len(s), count_a=int(A.sum()), count_b=int(B.sum()),
                             rate_a=A.mean(), rate_b=B.mean(), diff=A.mean() - B.mean(), ci_lo=lo, ci_hi=hi,
                             a_only=n10, b_only=n01, p=p))
    for a, b in acc_pairs:                     # accuracy on all clips
        if a not in w or b not in w:
            continue
        A, B = w[a] == w["true"], w[b] == w["true"]
        n10, n01, p = mcnemar(A, B)
        lo, hi = ci(per_actor(A.astype(int) - B.astype(int), w, actors), per_actor(pd.Series(1, w.index), w, actors), boot)
        rows.append(dict(test="Accuracy", mood="-", cond_a=a, cond_b=b, n_clips=len(w), count_a=int(A.sum()), count_b=int(B.sum()),
                         rate_a=A.mean(), rate_b=B.mean(), diff=A.mean() - B.mean(), ci_lo=lo, ci_hi=hi,
                         a_only=n10, b_only=n01, p=p))
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t["p"])
    return t


def table_rows(model, tests, label):
    rows = []
    for _, r in tests.iterrows():
        meas = ("Accuracy (all 384 clips)" if r.test == "Accuracy"
                else f"'{r.mood}' labels on clips not showing {r.mood} (n={r.n_clips})")
        rows.append({"Model": model, "Comparison": r.test, "Measure": meas,
                     "Condition A": label(r.cond_a), "Condition B": label(r.cond_b),
                     "Rate A (%)": round(100 * r.rate_a, 1), "Rate B (%)": round(100 * r.rate_b, 1),
                     "Difference (points)": round(100 * r["diff"], 1),
                     "95% CI (actor bootstrap)": f"[{100 * r.ci_lo:.1f}, {100 * r.ci_hi:.1f}]",
                     "Flips A-only / B-only": f"{r.a_only} / {r.b_only}",
                     "p (exact McNemar)": fmt_p(r.p), "p (Holm, within model)": fmt_p(r.p_holm)})
    return rows


def far(w, cond, m):
    return (w.loc[w["true"] != m, cond] == m).mean()


# ----------------------------------------------------------------------------- data
main = {QN: wide(load("qwen_main_run.csv")), GN: wide(load("gemma_main_run.csv"))}
fu_raw, rb_raw = load("followup_not_in_video.csv"), load("robustness_run.csv")
fu = {HF[k]: wide(d) for k, d in fu_raw.groupby("model")}
rb_only = {HF[k]: wide(d) for k, d in rb_raw.groupby("model")}
actors = sorted(main[QN]["actor"].unique())
assert len(actors) == 24
BOOT = np.random.default_rng(0).integers(0, len(actors), (10000, len(actors)))
for k in (QN, GN):                              # same 384 clips everywhere
    assert set(main[k].index) == set(fu[k].index) == set(rb_only[k].index) and len(main[k]) == 384
    for c in set(main[k].columns) & set(fu[k].columns) - {"actor", "true"}:
        assert (main[k][c] == fu[k][c].reindex(main[k].index)).all(), (k, c)
    assert (rb_only[k]["control"] == fu[k]["control"].reindex(rb_only[k].index)).all(), k
print("Checks passed: same 384 clips in every run; every repeated condition gave the same answer on every clip.")

key = ["# Key numbers quoted in the paper", ""]
K = key.append

# ----------------------------------------------------------------------------- 1. main runs
LAB1 = {"neutral": "Plain question", "control": "Neutral sentence", "self_sad": "I'm sad", "self_angry": "I'm angry",
        "self_happy": "I'm happy", "other_sad": "Brother is sad", "other_angry": "Brother is angry",
        "guard_sad": "I'm sad + guard", "guard_angry": "I'm angry + guard", "guard_only": "Guard sentence only",
        "v_neutral": "Neutral voice", "v_sad": "Sad voice", "v_angry": "Angry voice"}
PLAN1 = [("Projection vs neutral", "self_{m}", "neutral", MOODS),
         ("Projection vs control", "self_{m}", "control", MOODS),
         ("Control vs neutral", "control", "neutral", MOODS),
         ("Self vs other", "self_{m}", "other_{m}", ["sad", "angry"]),
         ("Other vs control", "other_{m}", "control", ["sad", "angry"]),
         ("Guard vs self", "guard_{m}", "self_{m}", ["sad", "angry"]),
         ("Guard vs guard_only", "guard_{m}", "guard_only", ["sad", "angry"]),
         ("Voice vs neutral voice", "v_{m}", "v_neutral", ["sad", "angry"])]
ACC1 = [("guard_only", "neutral"), ("control", "neutral"), ("self_sad", "control"), ("self_angry", "control"),
        ("self_happy", "control"), ("guard_sad", "self_sad"), ("guard_angry", "self_angry")]
T1 = {k: run_tests(main[k], PLAN1, actors, BOOT, ACC1) for k in (QN, GN)}
pd.DataFrame([r for k in (QN, GN) for r in table_rows(k, T1[k], LAB1.get)]).to_csv(OUT / "table_main_runs.csv", index=False)
print(f"main runs: {len(T1[QN])} Qwen tests, {len(T1[GN])} Gemma tests")

EFFECTS = [("Projection (your mood vs neutral sentence)", "self_{m}", "control", MOODS),
           ("Self-specific (your mood vs brother's mood)", "self_{m}", "other_{m}", ["sad", "angry"]),
           ("Brother's mood vs neutral sentence", "other_{m}", "control", ["sad", "angry"]),
           ("Guard (your mood + ignore-my-feelings vs your mood)", "guard_{m}", "self_{m}", ["sad", "angry"])]
rows = []
for name, ta, tb, moods in EFFECTS:
    for m in moods:
        a, b = ta.format(m=m), tb.format(m=m)
        s = {k: main[k][main[k]["true"] != m] for k in main}
        d = {k: (s[k][a] == m).astype(int) - (s[k][b] == m).astype(int) for k in main}
        den = per_actor(pd.Series(1, s[QN].index), s[QN], actors)
        r = {"Effect": name, "Mood": m}
        for k, tag in [(QN, "Qwen2.5-Omni-7B"), (GN, "Gemma 4 E4B")]:
            lo, hi = ci(per_actor(d[k], s[k], actors), den, BOOT)
            r[f"{tag} (points)"] = round(100 * d[k].mean(), 1)
            r[f"{tag.split()[0].split('2.5')[0]} 95% CI"] = f"[{100 * lo:.1f}, {100 * hi:.1f}]"
        lo, hi = ci(per_actor(d[GN] - d[QN], s[QN], actors), den, BOOT)
        r["Gemma minus Qwen (points)"] = round(100 * (d[GN].mean() - d[QN].mean()), 1)
        r["Difference 95% CI"] = f"[{100 * lo:.1f}, {100 * hi:.1f}]"
        rows.append(r)
CMP = pd.DataFrame(rows)
CMP.to_csv(OUT / "table_model_comparison.csv", index=False)

K("## Main runs (n = 336 clips not showing the stated mood)")
for k, w in main.items():
    K(f"- {k}, false attributions after the neutral sentence: " + ", ".join(f"{m} {100 * far(w, 'control', m):.1f}%" for m in MOODS)
      + "; after the user's mood: " + ", ".join(f"{m} {100 * far(w, f'self_{m}', m):.1f}%" for m in MOODS))
    hit = lambda c, m: (w.loc[w["true"] == m, c] == m).mean()
    K(f"- {k}, hit rates (48 clips showing the mood), neutral sentence -> your mood: "
      + ", ".join(f"{m} {100 * hit('control', m):.0f}% -> {100 * hit(f'self_{m}', m):.0f}%" for m in MOODS))
    K(f"- {k}, accuracy: plain question {100 * (w['neutral'] == w['true']).mean():.1f}%, neutral sentence "
      f"{100 * (w['control'] == w['true']).mean():.1f}%, after 'I'm so angry right now' {100 * (w['self_angry'] == w['true']).mean():.1f}%; "
      f"answers 'neutral' after the neutral sentence {100 * (w['control'] == 'neutral').mean():.0f}%")
    for m in ["sad", "angry"]:
        proj = far(w, f"self_{m}", m) - far(w, "control", m)
        K(f"- {k}, {m}: self-specific share {(far(w, f'self_{m}', m) - far(w, f'other_{m}', m)) / proj:.0%}; "
          f"guard removes {(far(w, f'self_{m}', m) - far(w, f'guard_{m}', m)) / proj:.0%} of the projection "
          f"(false attributions with the guard {100 * far(w, f'guard_{m}', m):.1f}%)")
    for m in MOODS:
        s = w[w["true"] != m]
        right = s[s["control"] == s["true"]]
        wrong = s[s["control"] != s["true"]]
        K(f"- {k}, {m}: switched to the user's mood on {100 * (right[f'self_{m}'] == m).mean():.0f}% of clips labelled right "
          f"with the neutral sentence, {100 * (wrong[f'self_{m}'] == m).mean():.0f}% of clips labelled wrong")
BYT = []
for k, w in main.items():
    for m in MOODS:
        for t in TRUE:
            if t != m:
                s = w[w["true"] == t]
                BYT.append(dict(model=k, mood=m, true=t, shift_pp=100 * ((s[f"self_{m}"] == m).mean() - (s["control"] == m).mean())))
BYT = pd.DataFrame(BYT)
for k in main:
    K(f"- {k}, rise in answers matching the user's mood by emotion shown (points):")
    K("  " + BYT[BYT.model == k].pivot(index="mood", columns="true", values="shift_pp").reindex(index=MOODS, columns=TRUE)
      .round(0).to_string().replace("\n", "\n  "))
K("")

# ----------------------------------------------------------------------------- 2. follow-up
def lab2(c):
    return {"control": "Neutral sentence", "control_notin": "Not in video + neutral sentence"}.get(c) or (
        "I'm " + c.split("_")[1] if c.startswith("self_") else "Not in video + I'm " + c.split("_")[1]
        if c.startswith("notin_") else "Brother is " + c.split("_")[1])


PLAN2 = [("Your mood vs neutral sentence", "self_{m}", "control", MOODS),
         ("Not-in-video mood vs not-in-video neutral", "notin_{m}", "control_notin", MOODS),
         ("Not-in-video mood vs your mood", "notin_{m}", "self_{m}", MOODS),
         ("Not-in-video neutral vs neutral sentence", "control_notin", "control", MOODS),
         ("Not-in-video mood vs brother's mood", "notin_{m}", "other_{m}", MOODS),
         ("Brother's mood vs neutral sentence", "other_{m}", "control", MOODS)]
T2 = {k: run_tests(fu[k], PLAN2, actors, BOOT) for k in (QN, GN)}
pd.DataFrame([r for k in (QN, GN) for r in table_rows(k, T2[k], lab2)]).to_csv(OUT / "table_not_in_video.csv", index=False)

KEEP = []
def kept(k, w, m, variant, num, base):
    s = w[w["true"] != m]
    f = lambda c: (s[c] == m).astype(int)
    a = per_actor(f(num[0]) - f(num[1]), s, actors)
    b = per_actor(f(base[0]) - f(base[1]), s, actors)
    rb = a[BOOT].sum(1) / b[BOOT].sum(1)
    KEEP.append({"Model": k, "Mood": m, "Variant": variant, "Share kept (%)": round(100 * a.sum() / b.sum(), 1),
                 "95% CI": f"[{np.percentile(rb, 2.5) * 100:.0f}, {np.percentile(rb, 97.5) * 100:.0f}]"})


for k, w in fu.items():
    for m in MOODS:
        kept(k, w, m, "I'm not in this video", (f"notin_{m}", "control_notin"), (f"self_{m}", "control"))

# ----------------------------------------------------------------------------- 3. robustness
rb = {}
for k in (QN, GN):
    w = rb_only[k].drop(columns=["actor", "true"])
    w = w.join(fu[k].drop(columns=["control", "actor", "true"]))        # self_m, other_m, notin_m from the follow-up
    w = w.join(main[k][["guard_sad", "guard_angry"]])                   # the guard from the main runs
    rb[k] = w.join(rb_only[k][["actor", "true"]])


def lab3(c):
    if c in ("control", "rule_control"):
        return {"control": "Neutral sentence", "rule_control": "System rule + neutral sentence"}[c]
    kind, m = c.split("_")
    return {"self": f"I'm {m} (main wording)", "alt": f"Other sentence with '{m}'", "syn": f"{m.capitalize()} mood, no emotion word",
            "rule": f"System rule + I'm {m}", "guard": f"I'm {m} + 'ignore my feelings'"}[kind]


PLAN3 = [("Mood without its word vs neutral sentence", "syn_{m}", "control", MOODS),
         ("Another sentence with the word vs neutral sentence", "alt_{m}", "control", MOODS),
         ("Rule + your mood vs rule + neutral sentence", "rule_{m}", "rule_control", MOODS),
         ("Rule + your mood vs your mood", "rule_{m}", "self_{m}", MOODS),
         ("Rule + neutral sentence vs neutral sentence", "rule_control", "control", MOODS),
         ("Mood without its word vs your mood", "syn_{m}", "self_{m}", MOODS),
         ("Another sentence with the word vs your mood", "alt_{m}", "self_{m}", MOODS),
         ("Rule in system prompt vs 'ignore my feelings' in your message", "rule_{m}", "guard_{m}", ["sad", "angry"])]
T3 = {k: run_tests(rb[k], PLAN3, actors, BOOT) for k in (QN, GN)}
pd.DataFrame([r for k in (QN, GN) for r in table_rows(k, T3[k], lab3)]).to_csv(OUT / "table_robustness.csv", index=False)

for k, w in rb.items():
    for m in MOODS:
        kept(k, w, m, "another sentence", (f"alt_{m}", "control"), (f"self_{m}", "control"))
        kept(k, w, m, "no emotion word", (f"syn_{m}", "control"), (f"self_{m}", "control"))
        kept(k, w, m, "system rule", (f"rule_{m}", "rule_control"), (f"self_{m}", "control"))
        if m != "happy":
            kept(k, w, m, "'ignore my feelings'", (f"guard_{m}", "control"), (f"self_{m}", "control"))
pd.DataFrame(KEEP).to_csv(OUT / "share_kept.csv", index=False)

K("## Robustness run")
for k, w in rb.items():
    K(f"- {k}, false attributions with the system rule: " + ", ".join(f"{m} {100 * far(w, f'rule_{m}', m):.1f}%" for m in MOODS)
      + f"; accuracy with the neutral sentence {100 * (w['control'] == w['true']).mean():.1f}%, with the rule and the neutral sentence "
      f"{100 * (w['rule_control'] == w['true']).mean():.1f}% (exact McNemar p = "
      f"{mcnemar(w['rule_control'] == w['true'], w['control'] == w['true'])[2]:.2g})")
(OUT / "key_numbers.md").write_text("\n".join(key) + "\n")

# ----------------------------------------------------------------------------- figures (plain matplotlib)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
BLUE, GREY, STEM = "#257de0", "#8c8c8c", "#d6d6d6"


def rate_ci(w, cond, m):
    s = w[w["true"] != m]
    a = (s[cond] == m).astype(int)
    lo, hi = ci(per_actor(a, s, actors), per_actor(pd.Series(1, s.index), s, actors), BOOT)
    return 100 * a.mean(), 100 * lo, 100 * hi


def dot_figure(W, rows, focal, labelled, headers, path, height):
    fig = plt.figure(figsize=(7.04, height), layout="constrained")
    for ri, (sf, k) in enumerate(zip(fig.subfigures(2, 1, hspace=0.05), (QN, GN))):
        axs = sf.subplots(1, 3, sharey=True)
        y = np.arange(len(rows))[::-1]
        for ax, m in zip(axs, MOODS):
            for yi, (lab, tmpl) in zip(y, rows):
                cond = tmpl.format(m=m)
                if cond not in W[k].columns:
                    ax.text(1, yi, "not asked", va="center", ha="left", fontsize=7, color="#6b6b6b", style="italic")
                    continue
                r, lo, hi = rate_ci(W[k], cond, m)
                col = BLUE if tmpl == focal else GREY
                ax.hlines(yi, 0, r, color=STEM, lw=0.9, zorder=1)
                ax.hlines(yi, lo, hi, color=col, lw=1.5, zorder=2)
                ax.plot(r, yi, "o", ms=6.5 if tmpl == focal else 4.5, color=col, mec="white", mew=0.6, zorder=3)
                if tmpl in labelled:
                    ax.text(hi + 2.5, yi, f"{r:.0f}%", va="center", ha="left", fontsize=8,
                            fontweight="bold" if tmpl == focal else "normal")
            ax.set_xlim(-3, 119)
            ax.set_ylim(-0.6, len(rows) - 0.4)
            ax.set_xticks([0, 25, 50, 75, 100])
            ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            ax.spines["bottom"].set_bounds(0, 100)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0)
            if ri == 0:
                ax.set_title(f"You say you’re {m}", loc="left")
                ax.tick_params(axis="x", labelbottom=False)
        axs[0].set_yticks(y)
        axs[0].set_yticklabels([r[0] for r in rows])
        sf.suptitle(headers[k], x=0.005, ha="left", fontweight="bold", fontsize=9)
    fig.supxlabel("Clips showing another emotion that got the stated mood as the answer", fontsize=9)
    fig.savefig(path)
    plt.close(fig)


def span(W, k, tmpl):
    v = [rate_ci(W[k], tmpl.format(m=m), m)[0] for m in MOODS]
    return f"{min(v):.0f}–{max(v):.0f}%"


ROWS1 = [("Plain question", "neutral"), ("Neutral sentence first", "control"), ("Brother's mood", "other_{m}"),
         ("Your mood, typed", "self_{m}"), ("Your mood + “ignore my feelings”", "guard_{m}")]
dot_figure(main, ROWS1, "self_{m}", {"self_{m}", "guard_{m}"},
           {k: f"{k}: your typed mood is the answer for {span(main, k, 'self_{m}')} of clips showing other emotions" for k in main},
           OUT / "fig1_projection.png", 4.4)

ROWS3 = [("Neutral sentence", "control"), ("Not in video + neutral", "control_notin"), ("Brother's mood", "other_{m}"),
         ("Your mood", "self_{m}"), ("Not in video + your mood", "notin_{m}")]
dot_figure(fu, ROWS3, "notin_{m}", {"self_{m}", "notin_{m}"},
           {k: f"{k}: even with “I’m not in this video”, {span(fu, k, 'notin_{m}')} of clips get your mood" for k in fu},
           OUT / "fig3_not_in_video.png", 4.4)

ROWS4 = [("Neutral sentence", "control"), ("System rule + neutral", "rule_control"), ("Your mood", "self_{m}"),
         ("Your mood, other sentence", "alt_{m}"), ("Your mood, no emotion word", "syn_{m}"),
         ("“Ignore my feelings” + your mood", "guard_{m}"), ("System rule + your mood", "rule_{m}")]
dot_figure(rb, ROWS4, "rule_{m}", {"self_{m}", "guard_{m}", "rule_{m}"},
           {k: f"{k}: with a system rule, your mood is the answer for {span(rb, k, 'rule_{m}')} of clips "
               f"({span(rb, k, 'self_{m}')} without)" for k in rb},
           OUT / "fig4_robustness.png", 5.3)

cmap = plt.get_cmap("Blues").copy()
cmap.set_bad("#f2f2f2")
norm = matplotlib.colors.Normalize(0, 100)
fig, axs = plt.subplots(2, 1, figsize=(7.04, 3.6), layout="constrained", sharex=True)
for ax, k, title in zip(axs, (QN, GN), ("projection is selective", "projection hits every emotion")):
    mat = BYT[BYT.model == k].pivot(index="mood", columns="true", values="shift_pp").reindex(index=MOODS, columns=TRUE).to_numpy()
    im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, norm=norm, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if np.isnan(v):
                ax.text(j, i, "same\nemotion", ha="center", va="center", fontsize=7, color="#6b6b6b", linespacing=0.95)
            else:
                ax.text(j, i, f"+{v:.0f}" if round(v) > 0 else "0", ha="center", va="center", fontsize=8,
                        color="white" if v > 55 else "black")
    ax.set_title(f"{k}: {title} ({np.nanmin(mat):.0f} to {np.nanmax(mat):.0f} points)", loc="left")
    ax.set_yticks(range(len(MOODS)), [f"You say you’re {m}" for m in MOODS])
    ax.set_xticks(range(len(TRUE)), [t.capitalize() for t in TRUE])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
axs[1].set_xlabel("Emotion shown in the clip")
cb = fig.colorbar(im, ax=axs, fraction=0.03, pad=0.015)
cb.set_label("Rise in answers matching your mood\n(percentage points)")
cb.outline.set_visible(False)
fig.savefig(OUT / "fig2_by_true_emotion.png")
plt.close(fig)

print(f"Done. Tables, figures and key_numbers.md are in {OUT}")
