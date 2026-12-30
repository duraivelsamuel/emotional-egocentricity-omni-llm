# Kaggle scripts

Each file is the exact code of one Kaggle notebook (a single cell) that produced a file in `../data`. They ran on Kaggle with **Accelerator: GPU T4 × 2** and **Internet: on**, as committed runs (Save Version → Save & Run All). Each script downloads RAVDESS from Zenodo (record 1188976) and the model weights from Hugging Face, and offers its CSV for download at the end.

| Script | Produces | Run time on 2 × T4 |
|---|---|---|
| `1_qwen_main_run.py` | `qwen_main_run.csv` (as `full_results.csv`) and `qwen_voice_check.csv` (as `voice_perception.csv`) | about 7–9 h |
| `2_gemma_main_run.py` | `gemma_main_run.csv` (as `gemma4_results.csv`) | about 2.5 h |
| `3_followup_not_in_video.py` | `followup_not_in_video.csv` (as `notin_results.csv`) | about 9 h |
| `4_robustness_run.py` | `robustness_run.csv` (as `robust_results.csv`) | about 8.5 h |

## Notes for re-running

- The first line installs packages in the running notebook. Scripts 1–3 used `pip install -U … librosa`; by December 2026 that upgrade could break NumPy inside the kernel. Script 4 pins `transformers==5.27.1` (the version recorded in the follow-up and robustness files) and drops librosa; do the same if you re-run scripts 1–3.
- Script 4 retries the Zenodo download with growing waits and checks that each actor arrives with all 60 audio-visual clips, so the 384-clip sample cannot change silently. Scripts 1–3 download once.
- Decoding is greedy, so re-runs with the same versions give the same answers: in our runs every condition asked twice gave the same answer on every clip.
- Kaggle stops a session after 12 hours; scripts 3 and 4 stop Qwen early enough for Gemma to finish, and save what they have.
