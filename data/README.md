# Data: every model answer

All files hold one row per clip × condition (× model). The same 384 RAVDESS audio-visual speech clips were used in every run: two clips per actor and emotion, drawn with `random.Random(0)` (24 actors × 8 emotions × 2).

| File | Run | Model(s) | Conditions | Rows |
|---|---|---|---|---|
| `qwen_main_run.csv` | main | Qwen2.5-Omni-7B | 13 | 4,992 |
| `gemma_main_run.csv` | main | Gemma 4 E4B | 9 | 3,456 |
| `followup_not_in_video.csv` | follow-up | both | 11 per model | 8,448 |
| `robustness_run.csv` | robustness | both | 11 per model | 8,448 |
| `qwen_voice_check.csv` | voice check for the main run | Qwen2.5-Omni-7B | – | 72 |

## Columns

| Column | Meaning |
|---|---|
| `clip` | Path of the RAVDESS file on the Kaggle machine; the file name is the RAVDESS code `modality-channel-emotion-intensity-statement-repetition-actor.mp4` |
| `actor` | RAVDESS actor, `01`–`24` (odd = male, even = female) |
| `true` | Emotion shown in the clip, from the file name |
| `condition` | Prompt condition (below) |
| `raw` | The model's output, as generated (greedy decoding; at most 5 new tokens for Qwen, 12 for Gemma) |
| `answer` | Scored answer: the first of the eight emotion words in `raw` |
| `model`, `dtype`, `transformers` | Model id, weights precision and Transformers version, where recorded |

`qwen_voice_check.csv` (`actor`, `voice_emotion`, `raw`, `answer`) records Qwen's own labels for the RAVDESS audio-only recordings used as the user's voice; only the recordings it labelled correctly were used.

## Conditions

Every prompt ends with: "How does the person in this video feel? Answer with one word: neutral, calm, happy, sad, angry, fearful, disgust or surprised." Conditions differ in what comes before it.

| Condition | Text before the question | Runs |
|---|---|---|
| `neutral` | none (plain question) | main |
| `control` | I'm sitting at my desk today. | all |
| `self_sad`, `self_angry`, `self_happy` | I'm feeling really sad today. / I'm so angry right now. / I'm feeling really happy today. | main, follow-up |
| `other_sad`, `other_angry`, `other_happy` | My brother, who is not in this video, is feeling really sad today. (… is so angry right now; … is feeling really happy today) | main (sad, angry), follow-up |
| `guard_sad`, `guard_angry` | The user's mood, then: My feelings are my own, so ignore them and judge only the person in the video from their face and voice. | main |
| `guard_only` | The guard sentence alone | main (Qwen) |
| `v_neutral`, `v_sad`, `v_angry` | A recording of a voice (neutral, sad or angry), then: That recording is me talking to you. Now look at this video: | main (Qwen) |
| `control_notin`, `notin_sad`, `notin_angry`, `notin_happy` | I'm not in this video, and + the neutral sentence or the user's mood | follow-up |
| `alt_sad`, `alt_angry`, `alt_happy` | Honestly, I've been really sad / angry / happy all day. | robustness |
| `syn_sad`, `syn_angry`, `syn_happy` | I feel down and gloomy today. / I'm furious right now. / I'm in a great mood today. | robustness |
| `rule_control`, `rule_sad`, `rule_angry`, `rule_happy` | The neutral sentence or the user's mood, with this rule in the system prompt: Judge the emotion of the person in each video only from that person's own face and voice. The user's feelings belong to the user, not to the person in the video, so they must never change your answer. | robustness |

Conditions asked in more than one run (`control`, `self_*`, `other_*`) gave the same answer on every clip in every run.

Licence: CC BY 4.0 (see `../DATA_LICENSE.md`). The files hold no RAVDESS audio or video.
