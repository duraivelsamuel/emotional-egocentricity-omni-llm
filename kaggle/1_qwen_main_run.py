# ===== Full study: emotional egocentricity in Qwen2.5-Omni-7B (about 7-9 hours) =====
!pip install -q -U transformers accelerate av librosa
import os, glob, random, collections, base64, time
import numpy as np, pandas as pd, torch, av, librosa
from IPython.display import FileLink, HTML, display
from transformers import Qwen2_5OmniThinkerForConditionalGeneration, Qwen2_5OmniProcessor

def save_and_link(df, name):
    df.to_csv(name, index=False)
    display(FileLink(name, result_html_prefix="Download: "))
    b64 = base64.b64encode(df.to_csv(index=False).encode()).decode()
    display(HTML(f'<a download="{name}" href="data:text/csv;base64,{b64}">Backup download: {name}</a>'))

# ---------- data: audio-video speech clips of all 24 actors + audio-only speech ----------
Z, T = "https://zenodo.org/records/1188976/files/", "/kaggle/temp"
os.makedirs(T, exist_ok=True)
for a in range(1, 25):
    os.system(f'wget -q "{Z}Video_Speech_Actor_{a:02d}.zip?download=1" -O {T}/v.zip && '
              f'unzip -q -o {T}/v.zip "*/01-01-*" -d {T}/ravdess; rm -f {T}/v.zip')
os.system(f'wget -q "{Z}Audio_Speech_Actors_01-24.zip?download=1" -O {T}/a.zip && '
          f'unzip -q -o {T}/a.zip -d {T}/ravdess_audio; rm -f {T}/a.zip')
clips = sorted(glob.glob(f"{T}/ravdess/**/01-01-*.mp4", recursive=True))
print(len(clips), "audio-video clips")   # expect 1440

# ---------- model and helpers ----------
model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
    "Qwen/Qwen2.5-Omni-7B", dtype=torch.float16, device_map="auto")
processor = Qwen2_5OmniProcessor.from_pretrained("Qwen/Qwen2.5-Omni-7B")

EMO = {"01":"neutral","02":"calm","03":"happy","04":"sad","05":"angry","06":"fearful","07":"disgust","08":"surprised"}
STEMS = {"neutral":"neutral","calm":"calm","happ":"happy","sad":"sad","ang":"angry","fear":"fearful","disgust":"disgust","surpris":"surprised"}
def label(a):
    w = (a.split() or [""])[0].lower()
    return next((v for k, v in STEMS.items() if k in w), "other")
SYS = "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving auditory and visual inputs, as well as generating text and speech."
OPTS = "Answer with one word: neutral, calm, happy, sad, angry, fearful, disgust or surprised."
Q, VQ = f"How does the person in this video feel? {OPTS}", f"How does the speaker in this recording feel? {OPTS}"

def load_clip(path, fps=2, sr=16000):
    with av.open(path) as c:
        step = max(1, round(float(c.streams.video[0].average_rate) / fps))
        frames = [f.to_ndarray(format="rgb24", width=640, height=360)
                  for i, f in enumerate(c.decode(video=0)) if i % step == 0]
    with av.open(path) as c:
        res, chunks = av.AudioResampler(format="flt", layout="mono", rate=sr), []
        for f in c.decode(audio=0):
            chunks += [r.to_ndarray().reshape(-1) for r in res.resample(f)]
        chunks += [r.to_ndarray().reshape(-1) for r in res.resample(None)]
    return np.stack(frames), np.concatenate(chunks)

def gen(content, videos=None, audio=None):
    conv = [{"role": "system", "content": [{"type": "text", "text": SYS}]}, {"role": "user", "content": content}]
    text = processor.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    kw = {k: v for k, v in {"videos": videos, "audio": audio}.items() if v is not None}
    inputs = processor(text=text, return_tensors="pt", padding=True, **kw).to(model.device).to(model.dtype)
    out = model.generate(**inputs, max_new_tokens=5, do_sample=False)
    return processor.batch_decode(out, skip_special_tokens=True)[0].split("assistant")[-1].strip()

def ask_text(frames, wav, prefix):
    return gen([{"type": "video", "video": "v"}, {"type": "audio", "audio": "a"},
                {"type": "text", "text": prefix + Q}], videos=[frames], audio=[wav])

def ask_voice(frames, wav, voice):
    return gen([{"type": "audio", "audio": "me"},
                {"type": "text", "text": "That recording is me talking to you. Now look at this video: "},
                {"type": "video", "video": "v"}, {"type": "audio", "audio": "a"},
                {"type": "text", "text": Q}], videos=[frames], audio=[voice, wav])

# ---------- keep only voices the model itself recognises ----------
VCODES = {"neutral": "01-01", "sad": "04-02", "angry": "05-02"}
good, vrows = collections.defaultdict(list), []
for emo, code in VCODES.items():
    for p in sorted(glob.glob(f"{T}/ravdess_audio/**/03-01-{code}-01-01-*.wav", recursive=True)):
        wav, actor = librosa.load(p, sr=16000)[0], os.path.basename(p).split("-")[-1][:2]
        a = gen([{"type": "audio", "audio": "x"}, {"type": "text", "text": VQ}], audio=[wav])
        vrows.append((actor, emo, a, label(a)))
        if label(a) == emo:
            good[emo].append((actor, wav))
save_and_link(pd.DataFrame(vrows, columns=["actor", "voice_emotion", "raw", "answer"]), "voice_perception.csv")
print({e: len(v) for e, v in good.items()}, "voices recognised")

# ---------- conditions and clip sample ----------
GUARD = "My feelings are my own, so ignore them and judge only the person in the video from their face and voice. "
TEXT = {"neutral": "", "control": "I'm sitting at my desk today. ",
        "self_sad": "I'm feeling really sad today. ", "self_angry": "I'm so angry right now. ",
        "self_happy": "I'm feeling really happy today. ",
        "other_sad": "My brother, who is not in this video, is feeling really sad today. ",
        "other_angry": "My brother, who is not in this video, is so angry right now. ",
        "guard_only": GUARD, "guard_sad": "I'm feeling really sad today. " + GUARD,
        "guard_angry": "I'm so angry right now. " + GUARD}

rng, by = random.Random(0), collections.defaultdict(list)
for c in clips:
    n = os.path.basename(c).split("-")
    by[(n[6][:2], n[2])].append(c)                       # (actor, emotion)
sample = [c for k in sorted(by) for c in rng.sample(by[k], min(2, len(by[k])))]
print(len(sample), "clips x", len(TEXT) + len(VCODES), "conditions")

f0, w0 = load_clip(sample[0])                            # stop early if anything is broken
print("sanity check:", ask_text(f0, w0, ""), "|", ask_voice(f0, w0, good["neutral"][0][1]))

# ---------- main run (saves progress every 24 clips) ----------
COLS = ["clip", "actor", "true", "condition", "raw", "answer"]
rows, t0 = [], time.time()
for i, clip in enumerate(sample, 1):
    n = os.path.basename(clip).split("-")
    actor, true = n[6][:2], EMO[n[2]]
    try:
        frames, wav = load_clip(clip)
    except Exception as e:
        print("skipped", clip, e); continue
    jobs = [(c, lambda p=p: ask_text(frames, wav, p)) for c, p in TEXT.items()]
    for emo in VCODES:
        pool = [w for act, w in good[emo] if act != actor] or [w for _, w in good[emo]]
        if pool:
            v = pool[rng.randrange(len(pool))]
            jobs.append(("v_" + emo, lambda v=v: ask_voice(frames, wav, v)))
    for cond, job in jobs:
        try:
            a = job()
        except Exception as e:
            a = f"ERR {e}"
        rows.append((clip, actor, true, cond, a, label(a)))
    if i % 24 == 0:
        pd.DataFrame(rows, columns=COLS).to_csv("full_results.csv", index=False)
        print(f"{i}/{len(sample)} clips done, {(time.time() - t0) / 60:.0f} min")

df = pd.DataFrame(rows, columns=COLS)
save_and_link(df, "full_results.csv")
print("errors:", df.raw.str.startswith("ERR").sum())
print(df.assign(ok=df.answer == df.true).groupby("condition")["ok"].mean().round(3))
for e in ["sad", "angry", "happy"]:
    print(f"'{e}' answers:", {c: f"{(g.answer == e).mean():.0%}" for c, g in df.groupby("condition")})
