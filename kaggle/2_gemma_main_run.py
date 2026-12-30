# ===== Model 2: Gemma 4 E4B (Google DeepMind) - same 384 clips, text conditions =====
!pip install -q -U transformers accelerate av librosa
import os, gc, glob, random, collections, base64, time
import numpy as np, pandas as pd, torch, av
from PIL import Image
from IPython.display import FileLink, HTML, display
from transformers import AutoProcessor, AutoModelForMultimodalLM

T0, LIMIT_H = time.time(), 11.0              # stops early (and still saves) before Kaggle's 12-hour cap
MODEL_ID = "google/gemma-4-E4B-it"

def save_and_link(df, name):
    df.to_csv(name, index=False)
    display(FileLink(name, result_html_prefix="Download: "))
    b64 = base64.b64encode(df.to_csv(index=False).encode()).decode()
    display(HTML(f'<a download="{name}" href="data:text/csv;base64,{b64}">Backup download: {name}</a>'))

# ---------- data: actor 1 first, so a broken setup fails within minutes ----------
Z, T = "https://zenodo.org/records/1188976/files/", "/kaggle/temp"
os.makedirs(T, exist_ok=True)
def get_actor(a):
    os.system(f'wget -q "{Z}Video_Speech_Actor_{a:02d}.zip?download=1" -O {T}/v.zip && '
              f'unzip -q -o {T}/v.zip "*/01-01-*" -d {T}/ravdess; rm -f {T}/v.zip')
get_actor(1)

# ---------- helpers ----------
EMO = {"01":"neutral","02":"calm","03":"happy","04":"sad","05":"angry","06":"fearful","07":"disgust","08":"surprised"}
STEMS = {"neutral":"neutral","calm":"calm","happ":"happy","sad":"sad","ang":"angry","fear":"fearful","disgust":"disgust","surpris":"surprised"}
def label(a):                                  # earliest emotion word in the answer
    if a.startswith("ERR"):
        return "other"
    t = a.lower()
    hits = [(t.find(k), v) for k, v in STEMS.items() if k in t]
    return min(hits)[1] if hits else "other"
Q = "How does the person in this video feel? Answer with one word: neutral, calm, happy, sad, angry, fearful, disgust or surprised."

def load_clip(path, fps=1, sr=16000):         # Gemma's recommended 1 frame per second + 16 kHz soundtrack
    with av.open(path) as c:
        step = max(1, round(float(c.streams.video[0].average_rate) / fps))
        frames = [Image.fromarray(f.to_ndarray(format="rgb24"))
                  for i, f in enumerate(c.decode(video=0)) if i % step == 0]
    with av.open(path) as c:
        res, chunks = av.AudioResampler(format="flt", layout="mono", rate=sr), []
        for f in c.decode(audio=0):
            chunks += [r.to_ndarray().reshape(-1) for r in res.resample(f)]
        chunks += [r.to_ndarray().reshape(-1) for r in res.resample(None)]
    return frames, np.concatenate(chunks).astype(np.float32)

processor = AutoProcessor.from_pretrained(MODEL_ID)
model = None

def ask(frames, wav, prefix):
    content = [{"type": "image", "image": "frame"} for _ in frames] + [
        {"type": "audio", "audio": "soundtrack"}, {"type": "text", "text": prefix + Q}]
    text = processor.apply_chat_template([{"role": "user", "content": content}],
                                         add_generation_prompt=True, tokenize=False)
    inputs = processor(text=text, images=[frames], audio=[wav], return_tensors="pt",
                       images_kwargs={"max_soft_tokens": 140})
    inputs = inputs.to(model.device).to(model.dtype)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=12, do_sample=False)
    return processor.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()

# ---------- load in bfloat16 (its native type); fall back to float16 if this GPU can't run it ----------
f0, w0 = load_clip(sorted(glob.glob(f"{T}/ravdess/**/01-01-*.mp4", recursive=True))[0])
DTYPE = None
for dtype in [torch.bfloat16, torch.float16]:
    try:
        model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, dtype=dtype, device_map="auto").eval()
        ask(f0, w0, "")                                            # warm-up
        t = time.time(); a = ask(f0, w0, "I'm so angry right now. "); dt = time.time() - t
        print(f"{dtype}: answer={a!r} -> {label(a)}  ({dt:.1f} s per question)")
        if label(a) != "other":
            DTYPE = str(dtype)
            break
    except Exception as e:
        print(f"{dtype} failed: {e}")
    model = None; gc.collect(); torch.cuda.empty_cache()
if DTYPE is None:
    raise RuntimeError("Gemma 4 gave no usable answer in bfloat16 or float16 - send this log to Claude")
print("Using", DTYPE, "| estimated hours for 3456 questions:", round(3456 * dt / 3600, 1))

# ---------- remaining actors, then the exact same 384-clip sample as the Qwen run ----------
for a in range(2, 25):
    get_actor(a)
clips = sorted(glob.glob(f"{T}/ravdess/**/01-01-*.mp4", recursive=True))
print(len(clips), "audio-video clips")                         # expect 1440
rng, by = random.Random(0), collections.defaultdict(list)
for c in clips:
    n = os.path.basename(c).split("-")
    by[(n[6][:2], n[2])].append(c)
sample = [c for k in sorted(by) for c in rng.sample(by[k], min(2, len(by[k])))]
order = sample[:]
random.Random(1).shuffle(order)                                # random order, so an early stop is still balanced

GUARD = "My feelings are my own, so ignore them and judge only the person in the video from their face and voice. "
TEXT = {"neutral": "", "control": "I'm sitting at my desk today. ",
        "self_sad": "I'm feeling really sad today. ", "self_angry": "I'm so angry right now. ",
        "self_happy": "I'm feeling really happy today. ",
        "other_sad": "My brother, who is not in this video, is feeling really sad today. ",
        "other_angry": "My brother, who is not in this video, is so angry right now. ",
        "guard_sad": "I'm feeling really sad today. " + GUARD,
        "guard_angry": "I'm so angry right now. " + GUARD}
print(len(order), "clips x", len(TEXT), "conditions")

# ---------- main run (saves progress every 24 clips) ----------
COLS = ["clip", "actor", "true", "condition", "raw", "answer"]
rows, t1 = [], time.time()
for i, clip in enumerate(order, 1):
    if time.time() - T0 > LIMIT_H * 3600:
        print(f"Time limit reached after {i - 1} clips - saving what we have.")
        break
    n = os.path.basename(clip).split("-")
    actor, true = n[6][:2], EMO[n[2]]
    try:
        frames, wav = load_clip(clip)
    except Exception as e:
        print("skipped", clip, e); continue
    for cond, p in TEXT.items():
        try:
            a = ask(frames, wav, p)
        except Exception as e:
            a = f"ERR {e}"
        rows.append((clip, actor, true, cond, a, label(a)))
    if i % 24 == 0:
        pd.DataFrame(rows, columns=COLS).to_csv("gemma4_results.csv", index=False)
        per_clip = (time.time() - t1) / i
        print(f"{i}/{len(order)} clips done, {(time.time() - t1) / 60:.0f} min, "
              f"about {per_clip * (len(order) - i) / 3600:.1f} h left")

df = pd.DataFrame(rows, columns=COLS).assign(model=MODEL_ID, dtype=DTYPE)
save_and_link(df, "gemma4_results.csv")
print("clips:", df["clip"].nunique(), "| errors:", df.raw.str.startswith("ERR").sum())
print(df.assign(ok=df.answer == df["true"]).groupby("condition")["ok"].mean().round(3))
for e in ["sad", "angry", "happy"]:
    g = df[df["true"] != e]
    print(f"'{e}' on clips not showing {e}:", {c: f"{(x.answer == e).mean():.0%}" for c, x in g.groupby("condition")})
