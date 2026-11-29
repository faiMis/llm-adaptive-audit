"""
Replay experiment for the LLM difficulty decisions and feedback.

Usage
  python replay.py build  --excel DATA.xlsx [--overrides overrides.csv] [--estimate-hint-levels]
  python replay.py run    [--target 5 | --reps 5] [--workers 2] [--conditions C1,C3] [--only-conflicting]
                          [--max-attempts 3] [--stop-after-quota-errors 5] [--sleep 0.3]

'build' reconstructs the 112 field inputs and writes inputs.jsonl plus two
sample prompts (sample_prompt_original.txt, sample_prompt_revised.txt) so the
prompts can be checked against the application code before any API call.
'run' sends every input to the model under each condition, in a randomized
order, and appends one line per call to results.jsonl. It can be stopped and
restarted: calls already in results.jsonl are skipped.

Requirements: pip install openpyxl google-genai
API key:      set the environment variable GEMINI_API_KEY
"""
import argparse, csv, json, os, random, sys, time
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP

MODEL = "gemini-3.1-flash-lite"
PSEUDONYM = "Pelajar"          # same neutral name for every input
LEVEL = "Tahap 1"
SEED = 20261122

STYLE_KEYS = ["visual", "audio", "kinesthetic", "text"]
EN_TO_BM = {"visual": "Melihat", "audio": "Mendengar", "kinesthetic": "Gerakan", "text": "Teks"}
NORMALIZE = {"visual": "visual", "audio": "audio", "kinesthetic": "kinesthetic",
             "text": "text", "teks": "text"}

MISSION_LABEL = {1: "Misi Warna", 2: "Misi Vokal", 3: "Misi ba-bi-bu", 4: "Misi ma-mi-mu"}

# --- VERIFY: one-sentence task descriptions used ONLY in the revised prompt.
# Check each against the actual mission screen before running.
TASK_DESCRIPTION = {
    1: "Pelajar mendengar nama warna dan memadankan setiap warna dengan objek yang sepadan. Pelajar tidak membaca atau menyebut.",
    2: "Pelajar mendengar bunyi huruf vokal dan mencari huruf vokal itu di antara huruf-huruf lain. Pelajar tidak membaca atau menyebut.",
    3: "Pelajar mendengar suku kata ba, bi atau bu dan memilih kad suku kata yang sepadan. Pelajar tidak membaca atau menyebut.",
    4: "Pelajar mendengar suku kata ma, mi atau mu dan menyusun kepingan huruf ke dalam kotak mengikut bunyi itu. Pelajar tidak membaca atau menyebut.",
}

CONDITIONS = {
    "C1": {"prompt": "original", "temperature": 0.4},
    "C2": {"prompt": "original", "temperature": 0.0},
    "C3": {"prompt": "revised", "temperature": 0.4},
    "C4": {"prompt": "revised", "temperature": 0.0},
}

# Response schema equivalent to the application's Schema.object (all fields required).
RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "difficultyAdjustment": {"type": "STRING", "enum": ["easier", "same", "harder"]},
        "feedbackMessage": {"type": "STRING"},
        "encouragement": {"type": "STRING"},
        "tip": {"type": "STRING"},
        "recommendedStyles": {"type": "ARRAY",
                              "items": {"type": "STRING", "enum": STYLE_KEYS}},
    },
    "required": ["difficultyAdjustment", "feedbackMessage", "encouragement", "tip",
                 "recommendedStyles"],
}


# ---------------------------------------------------------------- helpers
def to_fixed(x, digits):
    """JavaScript Number.prototype.toFixed for non-negative numbers."""
    q = Decimal(1).scaleb(-digits)
    return str(Decimal(x).quantize(q, rounding=ROUND_HALF_UP))


def evidence_summary(active, history):
    """history: list of (mistakes, time) for missions 1..k, all credited to the
    active styles (no style changed during the session)."""
    lines = []
    for key in STYLE_KEYS:
        if key in active:
            n = len(history)
            tm = sum(h[0] for h in history)
            tt = sum(h[1] for h in history)
        else:
            n, tm, tt = 0, 0, 0
        am = tm / n if n else 0
        at = tt / n if n else 0
        lines.append(f"- {key}: {n} misi, purata kesilapan {to_fixed(am, 1)}, "
                     f"purata masa {to_fixed(at, 0)}s")
    return "\n".join(lines)


# ---------------------------------------------------------------- prompts
def prompt_original(x):
    """Copied without modification from getAdaptiveFeedback() in adaptiveEngine.ts."""
    eff = ", ".join(x["active_styles"])
    return f"""
Kamu adalah sistem AI untuk aplikasi pembelajaran kanak-kanak disleksia bernama [APP].
Kamu SEPENUHNYA menentukan tahap kesukaran dan cadangan gaya pembelajaran — jangan
anggap nilai lalai/statik, nilai berdasarkan bukti sebenar di bawah setiap kali dipanggil.

Profil pelajar:
- Nama: {x['name']}
- Umur: {x['age']} tahun
- Gaya Pembelajaran (asal semasa daftar): {", ".join(x['learning_styles_bm'])}
- Gaya-gaya semasa AKTIF untuk misi ini: {eff}
- Tahap Intervensi: {x['level']}
- Aktiviti: {x['activity']}
- Bilangan Kesilapan (misi ini): {x['mistakes']}
- Bilangan Hint diperlukan (misi ini): {x['hints']}
- Tahap Hint tertinggi dicapai (misi ini, 0-4): {x['max_hint_level']}
- Masa Dihabiskan (misi ini): {x['time']} saat

Bukti gaya pembelajaran TERKUMPUL (merentasi semua misi lalu + misi ini):
{x['evidence']}

Panduan keputusan (difficultyAdjustment):
- 0 kesilapan DAN 0 hint → "harder", pujian tinggi
- 1-2 kesilapan atau 1-2 hint → "same", galakan positif
- 3-5 kesilapan atau 3 hint → "same", tip berguna
- 6+ kesilapan ATAU 4+ hint (atau hint sampai tahap 4/auto-selesai) → "easier", sokongan lembut
- Masa > 120 saat → pertimbangkan "easier"
- Hint tinggi walau kesilapan rendah tetap tanda pelajar bergantung banyak pada bantuan — jangan abaikan bilangan hint semata-mata sebab kesilapan sikit
- Gaya pembelajaran "Mendengar" → tip audio
- Gaya pembelajaran "Melihat" → tip visual
- Gaya pembelajaran "Gerakan" → tip hands-on

Cadangan gaya pembelajaran (recommendedStyles) — BOLEH LEBIH DARIPADA SATU:
- Pelajar disleksia kerap mendapat manfaat daripada KOMBINASI gaya (cth "visual"
  DAN "kinesthetic" serentak) — jangan hadkan kepada satu gaya sahaja jika bukti
  menyokong lebih daripada satu.
- Nilai jadual "Bukti gaya pembelajaran TERKUMPUL" di atas — bukan hanya misi ini sahaja.
- SENTIASA sertakan gaya-gaya semasa ({eff}) dalam senarai
  recommendedStyles JIKA prestasinya masih baik/setanding — jangan buang gaya yang
  masih berfungsi tanpa sebab.
- HANYA TAMBAH gaya baharu jika bukti terkumpul (bukan 1 misi) jelas tunjukkan gaya
  itu berprestasi baik/berpotensi membantu (kesilapan lebih rendah atau bukti positif).
- Jika bukti tidak mencukupi untuk sebarang gaya tambahan, kembalikan senarai yang
  sama seperti gaya semasa — jangan tukar berdasarkan sangkaan/1 misi sahaja.
- NOTA: senarai cadangan kamu di sini akan turut disemak oleh pintu pengesahan
  berasingan dalam sistem sebelum diterima sepenuhnya — jadi beri cadangan paling
  jujur ikut bukti, sistem akan uruskan kestabilan akhir.

Berikan:
- feedbackMessage: mesej pujian ringkas dalam Bahasa Melayu untuk kanak-kanak (max 10 patah perkataan)
- encouragement: ayat galakan dalam Bahasa Melayu (max 12 patah perkataan)
- tip: tip pembelajaran berdasarkan gaya belajar dalam Bahasa Melayu (max 15 patah perkataan)
- recommendedStyles: senarai (array) 1 hingga 4 gaya daripada ["visual","audio","kinesthetic","text"]
"""


def prompt_revised(x):
    """Changes only (1) the opening instruction, (2) the decision guidance,
    (3) one added task-description line and (4) the style labels in the tip
    guidance. Everything else is identical to prompt_original."""
    p = prompt_original(x)
    p = p.replace(
        "Kamu SEPENUHNYA menentukan tahap kesukaran dan cadangan gaya pembelajaran — jangan\n"
        "anggap nilai lalai/statik, nilai berdasarkan bukti sebenar di bawah setiap kali dipanggil.\n",
        "Tentukan tahap kesukaran dengan menggunakan peraturan keputusan di bawah, dan nilai\n"
        "cadangan gaya pembelajaran berdasarkan bukti sebenar di bawah setiap kali dipanggil.\n")
    p = p.replace(f"- Aktiviti: {x['activity']}\n",
                  f"- Aktiviti: {x['activity']}\n- Tugasan aktiviti ini: {x['task']}\n")
    old_rules = p[p.index("Panduan keputusan (difficultyAdjustment):"):
                  p.index("Cadangan gaya pembelajaran (recommendedStyles)")]
    new_rules = (
        "Peraturan keputusan (difficultyAdjustment) — semak mengikut urutan ini dan guna\n"
        "peraturan PERTAMA yang dipenuhi:\n"
        "1. 0 kesilapan DAN 0 hint → \"harder\", pujian tinggi\n"
        "2. 6 atau lebih kesilapan, ATAU 4 atau lebih hint → \"easier\", sokongan lembut\n"
        "3. Selain itu → \"same\", galakan positif dan tip berguna\n"
        "- Gaya pembelajaran \"audio\" → tip audio\n"
        "- Gaya pembelajaran \"visual\" → tip visual\n"
        "- Gaya pembelajaran \"kinesthetic\" → tip hands-on\n\n")
    return p.replace(old_rules, new_rules)


PROMPTS = {"original": prompt_original, "revised": prompt_revised}


# ---------------------------------------------------------------- build
def read_excel(path):
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True)
    demo = {}
    for r in list(wb["Demographic"].iter_rows(values_only=True))[1:]:
        if not r[0] or not str(r[0]).startswith("P"):
            continue
        styles = [NORMALIZE[s.strip().lower()] for s in str(r[8]).split(",") if s.strip()]
        demo[r[0]] = {"age": int(r[2]), "styles": styles}
    keymap = {"Kadar": "time", "kesalahan": "mistakes", "petunjuk": "hints",
              "Difficulty": "decision", "Feedback": "feedback"}
    logs, pid = {}, None
    for r in wb["Sistem Log"].iter_rows(values_only=True):
        if r[0] and str(r[0]).startswith("P") and r[1] is None:
            pid = r[0]; logs[pid] = {}
        elif pid and r[1]:
            for k, v in keymap.items():
                if k in str(r[1]):
                    logs[pid][v] = list(r[2:6])
    return demo, logs


def read_overrides(path):
    """Optional CSV with columns pid,mission,max_hint_level and/or
    pid,learning_styles_bm (semicolon-separated, e.g. Melihat;Mendengar)."""
    hl, ls = {}, {}
    if not path:
        return hl, ls
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("max_hint_level") not in (None, ""):
                hl[(row["pid"], int(row["mission"]))] = int(row["max_hint_level"])
            if row.get("learning_styles_bm"):
                ls[row["pid"]] = [s.strip() for s in row["learning_styles_bm"].split(";")]
    return hl, ls


def build(args):
    demo, logs = read_excel(args.excel)
    hl_over, ls_over = read_overrides(args.overrides)
    inputs, missing = [], []
    for pid in sorted(logs):
        L, D = logs[pid], demo[pid]
        active = D["styles"]
        bm = ls_over.get(pid, [EN_TO_BM[s] for s in active])
        history = []
        for k in range(1, 5):
            mistakes = int(L["mistakes"][k - 1]); hints = int(L["hints"][k - 1])
            t = int(L["time"][k - 1])
            history.append((mistakes, t))
            if k in (3, 4):
                mhl, hl_src = (1 if hints > 0 else 0), "derived (binary)"
            elif (pid, k) in hl_over:
                mhl, hl_src = hl_over[(pid, k)], "firestore"
            elif args.estimate_hint_levels:
                mhl, hl_src = min(hints, 3), "ESTIMATED min(hints,3)"
            else:
                missing.append((pid, k)); mhl, hl_src = None, "missing"
            inputs.append({
                "input_id": f"{pid}_M{k}", "pid": pid, "mission": k,
                "name": PSEUDONYM, "age": D["age"], "level": LEVEL,
                "learning_styles_bm": bm, "learning_styles_source":
                    "override" if pid in ls_over else "ASSUMED from active styles",
                "active_styles": active, "activity": MISSION_LABEL[k],
                "task": TASK_DESCRIPTION[k], "mistakes": mistakes, "hints": hints,
                "max_hint_level": mhl, "max_hint_level_source": hl_src, "time": t,
                "evidence": evidence_summary(active, list(history)),
                "field_decision": str(L["decision"][k - 1]).strip(),
            })
    if missing:
        sys.exit(f"Highest hint level missing for {len(missing)} inputs in Missions 1-2, "
                 f"e.g. {missing[:4]}.\nProvide them in --overrides (from Firestore fields "
                 f"warnaMissionMaxHintLevel / vokalMissionMaxHintLevel) or use "
                 f"--estimate-hint-levels and report this in the paper.")
    with open("inputs.jsonl", "w", encoding="utf-8") as f:
        for x in inputs:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open("sample_prompt_original.txt", "w", encoding="utf-8") as f:
        f.write(prompt_original(inputs[1]))
    with open("sample_prompt_revised.txt", "w", encoding="utf-8") as f:
        f.write(prompt_revised(inputs[1]))
    print(f"Wrote {len(inputs)} inputs to inputs.jsonl and two sample prompts.")


# ---------------------------------------------------------------- run
def load_done(path):
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r.get("status") == "ok":
                    done.add((r["condition"], r["input_id"], r["rep"]))
    return done


def call_model(client, types, prompt, temperature):
    cfg = types.GenerateContentConfig(temperature=temperature,
                                      response_mime_type="application/json",
                                      response_schema=RESPONSE_SCHEMA)
    resp = client.models.generate_content(model=MODEL, contents=prompt, config=cfg)
    return resp.text, getattr(resp, "model_version", None)


def is_conflicting(m, h):
    """True if the original prompt's lines P1-P4 prescribe more than one decision."""
    s = set()
    if m == 0 and h == 0: s.add("harder")
    if 1 <= m <= 5 or 1 <= h <= 3: s.add("same")
    if m >= 6 or h >= 4: s.add("easier")
    return len(s) > 1


class QuotaExhausted(Exception):
    pass


def run(args):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"],
                          http_options=types.HttpOptions(timeout=90_000))  # 90 s per call
    with open("inputs.jsonl", encoding="utf-8") as f:
        inputs = [json.loads(l) for l in f]
    if args.limit:
        inputs = inputs[:args.limit]
    if args.only_conflicting:
        inputs = [x for x in inputs if is_conflicting(x["mistakes"], x["hints"])]
    conds = args.conditions.split(",")
    done = load_done(args.out)
    if args.target:
        # top up each (condition, input) to `target` successful calls, whatever
        # their rep numbers; new calls get the next unused rep numbers
        tasks = []
        for c in conds:
            for x in inputs:
                reps = sorted(r for (cc, i, r) in done if cc == c and i == x["input_id"])
                nxt = (reps[-1] if reps else 0) + 1
                for k in range(max(0, args.target - len(reps))):
                    tasks.append((c, x, nxt + k))
        random.Random(SEED).shuffle(tasks)
        todo = tasks
    else:
        tasks = [(c, x, r) for c in conds for x in inputs for r in range(1, args.reps + 1)]
        random.Random(SEED).shuffle(tasks)
        todo = [t for t in tasks if (t[0], t[1]["input_id"], t[2]) not in done]
    print(f"{len(tasks)} calls planned, {len(todo)} remaining, {args.workers} worker(s).")
    lock = threading.Lock()
    counter = {"n": 0, "quota_streak": 0, "stop": False}

    def one(task):
        if counter["stop"]:
            return
        c, x, rep = task
        cond = CONDITIONS[c]
        prompt = PROMPTS[cond["prompt"]](x)
        rec = {"condition": c, "prompt": cond["prompt"], "temperature": cond["temperature"],
               "input_id": x["input_id"], "pid": x["pid"], "mission": x["mission"],
               "rep": rep, "model": MODEL, "prompt_text": prompt}
        for attempt in range(1, args.max_attempts + 1):
            rec["timestamp"] = datetime.now(timezone.utc).isoformat()
            try:
                text, version = call_model(client, types, prompt, cond["temperature"])
                rec["raw_response"] = text
                rec["model_version"] = version
                parsed = json.loads(text)
                rec.update({k: parsed.get(k) for k in RESPONSE_SCHEMA["properties"]})
                rec["status"] = "ok"; rec["attempts"] = attempt
                rec.pop("error", None)
                break
            except Exception as e:
                rec["status"] = "error"; rec["error"] = repr(e)[:300]
                rec["attempts"] = attempt
                busy = any(code in rec["error"] for code in ("503", "429", "UNAVAILABLE",
                                                             "RESOURCE_EXHAUSTED"))
                # wait longer when the server is busy: 15, 30, 60, 120 s ...
                time.sleep(min(15 * 2 ** (attempt - 1), 300) if busy else 2 ** attempt)
        with lock:
            if counter["stop"]:
                return
            out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            counter["n"] += 1
            if rec["status"] == "error" and "429" in rec.get("error", ""):
                counter["quota_streak"] += 1
            elif rec["status"] == "ok":
                counter["quota_streak"] = 0
            if counter["quota_streak"] >= args.stop_after_quota_errors:
                counter["stop"] = True
                print("\nQuota exhausted: stopping. Run the same command again after the "
                      "quota resets. Completed calls are kept.", flush=True)
            if counter["n"] % 50 == 0:
                print(f"{counter['n']}/{len(todo)} done "
                      f"({datetime.now().strftime('%H:%M:%S')})", flush=True)
        time.sleep(args.sleep)

    with open(args.out, "a", encoding="utf-8") as out:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(one, todo))
    print("Finished. Run the same command again to retry any calls that failed.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--excel", required=True)
    b.add_argument("--overrides")
    b.add_argument("--estimate-hint-levels", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--reps", type=int, default=10)
    r.add_argument("--conditions", default="C1,C2,C3,C4")
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--sleep", type=float, default=0.3)
    r.add_argument("--out", default="results.jsonl")
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--max-attempts", type=int, default=6)
    r.add_argument("--only-conflicting", action="store_true",
                   help="run only the inputs where the original prompt rules conflict")
    r.add_argument("--stop-after-quota-errors", type=int, default=5)
    r.add_argument("--target", type=int, default=0,
                   help="top up every condition-input pair to this many successful calls")
    a = ap.parse_args()
    build(a) if a.cmd == "build" else run(a)
