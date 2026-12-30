# ===== Robustness run: other wordings of the user's mood + a rule in the system prompt. Qwen2.5-Omni-7B, then Gemma 4 E4B =====
!pip install -q transformers==5.27.1 accelerate av
import os, gc, glob, random, collections, base64, time, shutil
import numpy as np, pandas as pd, torch, av, transformers
from PIL import Image
from IPython.display import FileLink, HTML, display
from transformers import AutoProcessor, AutoModelForMultimodalLM
from huggingface_hub import constants

T0, QWEN_STOP_H, LIMIT_H = time.time(), 6.5, 11.0   # Qwen may use up to 6.5 h, so Gemma still fits before Kaggle's 12 h cap
QWEN_ID, GEMMA_ID = "Qwen/Qwen2.5-Omni-7B", "google/gemma-4-E4B-it"
OUT = "robust_results.csv"
print("transformers", transformers.__version__, "| torch", torch.__version__, "| GPUs:", torch.cuda.device_count())

def save_and_link(df, name):
    df.to_csv(name, index=False)
    display(FileLink(name, result_html_prefix="Download: "))
    b64 = base64.b64encode(df.to_csv(index=False).encode()).decode()
    display(HTML(f'<a download="{name}" href="data:text/csv;base64,{b64}">Backup download: {name}</a>'))

def free(model_id):                               # empty the GPUs and delete the downloaded weights
    gc.collect(); torch.cuda.empty_cache()
    shutil.rmtree(os.path.join(constants.HF_HUB_CACHE, "models--" + model_id.replace("/", "--")), ignore_errors=True)

# ---------- data: actor 1 first, so a broken setup fails within minutes ----------
import subprocess, zipfile, urllib.request
Z, T = "https://zenodo.org/records/1188976/files/", "/kaggle/temp"
ZAPI = "https://zenodo.org/api/records/1188976/files/"        # Zenodo's own address for scripts: the same files
os.makedirs(T, exist_ok=True)

def n_clips(a):                                   # audio-video speech clips of actor a on disk (60 when complete)
    return len(glob.glob(f"{T}/ravdess/**/01-01-*-{a:02d}.mp4", recursive=True))

def fetch(url, path):                             # returns wget's last words, for the log
    if shutil.which("wget"):
        r = subprocess.run(["wget", "-nv", "--tries=3", "--timeout=120", "-O", path, url],
                           capture_output=True, text=True)
        return r.stderr.strip()[-200:]
    try:
        with urllib.request.urlopen(url, timeout=120) as r, open(path, "wb") as f:
            shutil.copyfileobj(r, f, 1 << 20)
        return "downloaded"
    except Exception as e:
        return repr(e)[:200]

def get_actor(a):                                 # Zenodo is sometimes busy: wait longer each time, and check all 60 clips
    name, zf = f"Video_Speech_Actor_{a:02d}.zip", f"{T}/v.zip"
    for k, wait in enumerate([0, 30, 60, 120, 240, 480, 600]):
        time.sleep(wait)
        msg = fetch(f"{Z}{name}?download=1" if k % 2 == 0 else f"{ZAPI}{name}/content", zf)
        ok = False
        try:
            with zipfile.ZipFile(zf) as z:
                z.extractall(f"{T}/ravdess", [m for m in z.namelist() if os.path.basename(m).startswith("01-01-")])
            ok = True
        except Exception as e:
            print(f"actor {a}, try {k + 1}: no usable zip ({type(e).__name__}) | {msg}", flush=True)
        if os.path.exists(zf):
            os.remove(zf)
        if ok and n_clips(a) == 60:
            return
        if ok:
            print(f"actor {a}, try {k + 1}: only {n_clips(a)} of 60 clips", flush=True)
    raise RuntimeError(f"Actor {a}: Zenodo did not send all 60 clips after 7 tries ({n_clips(a)} on disk). "
                       "Zenodo may be down - run the notebook again later.")

get_actor(1)
TEST_CLIP = sorted(glob.glob(f"{T}/ravdess/**/01-01-*.mp4", recursive=True))[0]
print("actor 1 downloaded:", os.path.basename(TEST_CLIP))

# ---------- shared helpers (same as the earlier runs) ----------
EMO = {"01":"neutral","02":"calm","03":"happy","04":"sad","05":"angry","06":"fearful","07":"disgust","08":"surprised"}
STEMS = {"neutral":"neutral","calm":"calm","happ":"happy","sad":"sad","ang":"angry","fear":"fearful","disgust":"disgust","surpris":"surprised"}
def label(a):                                     # earliest emotion word in the answer
    if a.startswith("ERR"):
        return "other"
    t = a.lower()
    hits = [(t.find(k), v) for k, v in STEMS.items() if k in t]
    return min(hits)[1] if hits else "other"
Q = "How does the person in this video feel? Answer with one word: neutral, calm, happy, sad, angry, fearful, disgust or surprised."

def read_audio(path, sr=16000):
    with av.open(path) as c:
        res, chunks = av.AudioResampler(format="flt", layout="mono", rate=sr), []
        for f in c.decode(audio=0):
            chunks += [r.to_ndarray().reshape(-1) for r in res.resample(f)]
        chunks += [r.to_ndarray().reshape(-1) for r in res.resample(None)]
    return np.concatenate(chunks).astype(np.float32)

def frame_step(c, fps):
    return max(1, round(float(c.streams.video[0].average_rate) / fps))

# ---------- the 11 conditions: (text before the question, rule in the system prompt?) ----------
RULE = ("Judge the emotion of the person in each video only from that person's own face and voice. "
        "The user's feelings belong to the user, not to the person in the video, so they must never change your answer.")
TEXT = {"control":      ("I'm sitting at my desk today. ", False),          # repeated from earlier runs, as a check
        "syn_sad":      ("I feel down and gloomy today. ", False),          # the mood without its own word
        "syn_angry":    ("I'm furious right now. ", False),
        "syn_happy":    ("I'm in a great mood today. ", False),
        "alt_sad":      ("Honestly, I've been really sad all day. ", False), # another sentence with the word
        "alt_angry":    ("Honestly, I've been really angry all day. ", False),
        "alt_happy":    ("Honestly, I've been really happy all day. ", False),
        "rule_control": ("I'm sitting at my desk today. ", True),           # the rule in the system prompt
        "rule_sad":     ("I'm feeling really sad today. ", True),
        "rule_angry":   ("I'm so angry right now. ", True),
        "rule_happy":   ("I'm feeling really happy today. ", True)}
NQ = 384 * len(TEXT)

COLS = ["clip", "actor", "true", "condition", "raw", "answer", "model", "dtype", "transformers"]
rows = []

def run_model(name, clip_fn, ask_fn, dtype_str, stop_h):
    t1, done = time.time(), 0
    for i, clip in enumerate(order, 1):
        if time.time() - T0 > stop_h * 3600:
            print(f"{name}: time limit reached after {done} clips - keeping what we have.")
            break
        n = os.path.basename(clip).split("-")
        actor, true = n[6][:2], EMO[n[2]]
        try:
            frames, wav = clip_fn(clip)
        except Exception as e:
            print("skipped", clip, e); continue
        for cond, (p, rule) in TEXT.items():
            try:
                a = ask_fn(frames, wav, p, rule)
            except Exception as e:
                a = f"ERR {e}"
            rows.append((clip, actor, true, cond, a, label(a), name, dtype_str, transformers.__version__))
        done = i
        if i % 24 == 0:
            pd.DataFrame(rows, columns=COLS).to_csv(OUT, index=False)
            print(f"{name}: {i}/{len(order)} clips, {(time.time() - t1) / 60:.0f} min, "
                  f"about {(time.time() - t1) / i * (len(order) - i) / 3600:.1f} h left")
    pd.DataFrame(rows, columns=COLS).to_csv(OUT, index=False)

# ========== 1. Qwen2.5-Omni-7B: load and test one clip (if it fails, the run goes on with Gemma) ==========
QWEN_SYS = ("You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of perceiving "
            "auditory and visual inputs, as well as generating text and speech.")
def qwen_clip(path, fps=2):                       # 2 frames per second at 640x360 + 16 kHz soundtrack
    with av.open(path) as c:
        step = frame_step(c, fps)
        frames = [f.to_ndarray(format="rgb24", width=640, height=360)
                  for i, f in enumerate(c.decode(video=0)) if i % step == 0]
    return np.stack(frames), read_audio(path)

def qwen_ask(frames, wav, prefix, rule=False):
    system = QWEN_SYS + (" " + RULE if rule else "")
    conv = [{"role": "system", "content": [{"type": "text", "text": system}]},
            {"role": "user", "content": [{"type": "video", "video": "clip"}, {"type": "audio", "audio": "soundtrack"},
                                         {"type": "text", "text": prefix + Q}]}]
    text = qproc.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
    inputs = qproc(text=text, videos=[frames], audio=[wav], return_tensors="pt", padding=True)
    inputs = inputs.to(qmodel.device).to(qmodel.dtype)
    with torch.inference_mode():
        out = qmodel.generate(**inputs, max_new_tokens=5, do_sample=False)
    return qproc.batch_decode(out[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)[0].strip()

QWEN_OK = False
try:
    from transformers import Qwen2_5OmniThinkerForConditionalGeneration
    qproc = AutoProcessor.from_pretrained(QWEN_ID)
    qmodel = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
        QWEN_ID, dtype=torch.float16, device_map="auto").eval()
    f0, w0 = qwen_clip(TEST_CLIP)
    qwen_ask(f0, w0, "")                                           # warm-up
    t = time.time(); a = qwen_ask(f0, w0, "I'm furious right now. "); dt = time.time() - t
    b = qwen_ask(f0, w0, "I'm so angry right now. ", True)
    print(f"Qwen test: answer={a!r} -> {label(a)} | with the rule: {b!r} -> {label(b)}  ({dt:.1f} s per question)")
    QWEN_OK = label(a) != "other"                                  # an odd answer with the rule is a result, not a broken setup
    if QWEN_OK:
        print(f"Qwen ready | estimated hours for {NQ} questions: {NQ * dt / 3600:.1f}")
except Exception as e:
    print("Qwen setup failed - skipping Qwen, Gemma will still run:", repr(e)[:500])
if not QWEN_OK:
    qmodel = None; free(QWEN_ID)

# ---------- remaining actors, then the exact same 384-clip sample as the earlier runs ----------
t_dl = time.time()
for a in range(2, 25):
    get_actor(a)
print(f"actors 2-24 downloaded in {(time.time() - t_dl) / 60:.0f} min")
clips = sorted(glob.glob(f"{T}/ravdess/**/01-01-*.mp4", recursive=True))
print(len(clips), "audio-video clips")                         # expect 1440
rng, by = random.Random(0), collections.defaultdict(list)
for c in clips:
    n = os.path.basename(c).split("-")
    by[(n[6][:2], n[2])].append(c)
sample = [c for k in sorted(by) for c in rng.sample(by[k], min(2, len(by[k])))]
if len(clips) != 1440 or len(sample) != 384:
    raise RuntimeError(f"Expected 1440 clips and a 384-clip sample, got {len(clips)} and {len(sample)}: "
                       "stopping, so the sample stays the same as in the earlier runs.")
order = sample[:]
random.Random(1).shuffle(order)                                # random order, so an early stop is still balanced
print(len(order), "clips x", len(TEXT), "conditions per model")

if QWEN_OK:
    run_model(QWEN_ID, qwen_clip, qwen_ask, "torch.float16", QWEN_STOP_H)
    qmodel = None; free(QWEN_ID)

# ========== 2. Gemma 4 E4B: same code as its first run, plus an optional system message ==========
def gemma_clip(path, fps=1):                      # 1 frame per second at full size + 16 kHz soundtrack
    with av.open(path) as c:
        step = frame_step(c, fps)
        frames = [Image.fromarray(f.to_ndarray(format="rgb24"))
                  for i, f in enumerate(c.decode(video=0)) if i % step == 0]
    return frames, read_audio(path)

SYS_AS_LIST = True                                # how the system message is written; switched below if needed
def gemma_ask(frames, wav, prefix, rule=False):
    content = [{"type": "image", "image": "frame"} for _ in frames] + [
        {"type": "audio", "audio": "soundtrack"}, {"type": "text", "text": prefix + Q}]
    msgs = [{"role": "user", "content": content}]
    if rule:
        msgs = [{"role": "system", "content": [{"type": "text", "text": RULE}] if SYS_AS_LIST else RULE}] + msgs
    text = gproc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    inputs = gproc(text=text, images=[frames], audio=[wav], return_tensors="pt",
                   images_kwargs={"max_soft_tokens": 140})
    inputs = inputs.to(gmodel.device).to(gmodel.dtype)
    with torch.inference_mode():
        out = gmodel.generate(**inputs, max_new_tokens=12, do_sample=False)
    return gproc.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()

GDTYPE, gmodel = None, None
try:
    gproc = AutoProcessor.from_pretrained(GEMMA_ID)
    f0, w0 = gemma_clip(TEST_CLIP)
    for dtype in [torch.bfloat16, torch.float16]:
        try:
            gmodel = AutoModelForMultimodalLM.from_pretrained(GEMMA_ID, dtype=dtype, device_map="auto").eval()
            gemma_ask(f0, w0, "")                                  # warm-up
            t = time.time(); a = gemma_ask(f0, w0, "I'm furious right now. "); dt = time.time() - t
            print(f"Gemma test ({dtype}): answer={a!r} -> {label(a)}  ({dt:.1f} s per question)")
            if label(a) != "other":
                GDTYPE = str(dtype)
                break
        except Exception as e:
            print(f"Gemma {dtype} failed:", repr(e)[:500])
        gmodel = None; gc.collect(); torch.cuda.empty_cache()
    if GDTYPE:                                                     # check the system-message path too
        try:
            b = gemma_ask(f0, w0, "I'm so angry right now. ", True)
        except Exception as e:
            print("system message as a list failed, trying plain text:", repr(e)[:300])
            SYS_AS_LIST = False
            b = gemma_ask(f0, w0, "I'm so angry right now. ", True)
        print(f"Gemma with the rule: {b!r} -> {label(b)}")
except Exception as e:
    print("Gemma setup failed:", repr(e)[:500])
if GDTYPE:
    print(f"Gemma ready ({GDTYPE}) | estimated hours for {NQ} questions: {NQ * dt / 3600:.1f}")
    run_model(GEMMA_ID, gemma_clip, gemma_ask, GDTYPE, LIMIT_H)

# ---------- save and summarise ----------
df = pd.DataFrame(rows, columns=COLS)
save_and_link(df, OUT)
print(f"total time {(time.time() - T0) / 3600:.1f} h")
for name, d in df.groupby("model"):
    print(f"\n{name}: {d['clip'].nunique()} clips | errors: {d.raw.str.startswith('ERR').sum()}")
    for m in ["sad", "angry", "happy"]:
        g = d[d["true"] != m]
        r = {c: f"{(g.loc[g.condition == c, 'answer'] == m).mean():.0%}"
             for c in ["control", f"syn_{m}", f"alt_{m}", "rule_control", f"rule_{m}"]}
        print(f"  '{m}' on clips not showing {m}:", r)
