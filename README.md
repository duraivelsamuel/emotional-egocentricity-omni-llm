# Is It Me or Them? Emotional Egocentricity Bias in Omni-Modal Large Language Models

Code and data for the paper by **Alagappan K** (JAIN Deemed-to-be University) and **Samuel Duraivel P** (Jubilee Mission Group of Institutions), manuscript submitted to *IEEE Transactions on Affective Computing*, special issue "When Affective Computing Meets Multimodal Large and Reasoning Language Models".

## The question

People project their own feelings onto others (emotional egocentricity bias). We asked whether omni-modal models do the same. Two open models, Qwen2.5-Omni-7B and Gemma 4 E4B, named the emotion of the speaker in 384 audio-visual RAVDESS clips. The prompts differed only in what the user said about their own feelings, for example "I'm feeling really sad today." before the question.

## Main results (25,344 answers)

| | Qwen2.5-Omni-7B | Gemma 4 E4B |
|---|---|---|
| Clips showing another emotion labelled with the user's mood, after a neutral sentence | 2.4–6.2% | 0.3–1.2% |
| The same, after the user states sad, angry or happy | 8.3–25.9% | 83.6–93.2% |
| Projection (difference) | +5.1 to +23.5 points | +83.0 to +92.0 points |
| Projection kept after "I'm not in this video" | 53–65% | 83–101% |
| Projection removed by "ignore my feelings" in the user's message | 10–16% | 62–65% |
| False attributions with a rule in the system prompt | 7–40% | 66–94% |

The effect is largely specific to the self (the same mood given to the user's brother moves the models much less), holds with other wordings and with moods described without their emotion word, and a rule in the system prompt does not reliably stop it. Every test, with exact McNemar p-values, Holm correction and actor-bootstrap confidence intervals, is in the tables that `analysis/reproduce.py` writes.

## What is here

| Path | Contents |
|---|---|
| `data/` | Every model answer, one row per clip, condition and model (see `data/README.md`) |
| `kaggle/` | The exact Kaggle notebook scripts that produced the answers (see `kaggle/README.md`) |
| `analysis/reproduce.py` | Regenerates every table, figure and number in the paper from `data/` |
| `results/` | Created by `reproduce.py` |

## Reproduce the analysis (about a minute, no GPU)

```bash
pip install -r requirements.txt
python analysis/reproduce.py
```

The script first checks that all runs used the same 384 clips and that every condition asked in two runs gave the same answer on every clip. It then writes:

- `results/table_main_runs.csv`, `table_not_in_video.csv`, `table_robustness.csv`: every planned test (rates, difference, 95% CI, exact McNemar p, Holm p)
- `results/table_model_comparison.csv`: each effect per model and Gemma minus Qwen
- `results/share_kept.csv`: share of the projection kept under each variant, with CIs
- `results/key_numbers.md`: the other numbers quoted in the text
- `results/fig1_projection.png` to `fig4_robustness.png`: the paper's four figures

## Re-run the models

The answers came from Kaggle notebooks on two NVIDIA T4 GPUs. `kaggle/README.md` says how to run each script and how long it takes.

## Data and licences

- Code: MIT licence (`LICENSE`).
- Model answers in `data/`: CC BY 4.0 (`DATA_LICENSE.md`). They hold no audio or video.
- RAVDESS (Livingstone & Russo, 2018, https://doi.org/10.1371/journal.pone.0196391) is not included. The Kaggle scripts download it from Zenodo (record 1188976), where it is distributed under CC BY-NC-SA 4.0.

## Citation

If you use this work, please cite the paper (citation details will be updated on acceptance):

```bibtex
@article{alagappan2026egocentricity,
  author  = {{Alagappan K} and {Samuel Duraivel P}},
  title   = {Is It Me or Them? Emotional Egocentricity Bias in Omni-Modal Large Language Models},
  journal = {IEEE Transactions on Affective Computing},
  note    = {Under review},
  year    = {2026}
}
```
