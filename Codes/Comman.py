import os, re, json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
Model_name = os.environ.get("MODEL_DIR", str(BASE_DIR / "Models/qwen3.5-0.8b"))
model_name2 = os.environ.get("MODEL_DIR", str(BASE_DIR / "Models/Qwen"))
END_TOKEN = "<|im_end|>"

cities = ["CAI", "DOH", "BEI", "TUN", "RAB"]
city_ar = {
    "CAI": "اللهجة المصرية (القاهرة)",
    "DOH": "اللهجة القطرية (الدوحة)",
    "BEI": "اللهجة اللبنانية (بيروت)",
    "TUN": "(تونس) اللهجة التونسية",
    "RAB": "اللهجة المغربية (الرباط)",
}
baseline_city_ar = {
    "CAI": "مصرية", "DOH": "خليجية", "BEI": "شامية", "TUN": "تونسية", "RAB": "مغربية",
}

decoding = {"max_new_tokens": 96, "do_sample": False}

system = """أنت محول متخصص باللهجات العربية.

الهدف: تحويل الجملة العربية العامية إلى العربية الفصحى الحديثة.

القواعد:
- حافظ على المعنى بالكامل والأسماء والأرقام والنفي والزمن ونوع الجملة.
- استخدم صياغة فصحى حديثة طبيعية، ولا تجعلها ترجمة حرفية.
- لا تنقل العامية إلى المخرج إذا أمكن استبدالها بلفظ فصيح.
- لا تضف أو تحذف معلومات.
- أخرج جملة واحدة فقط، بلا علامات اقتباس وبلا شرح وبلا تسمية.
"""
short_system = "حوّل الجملة من اللهجة العربية إلى الفصحى الحديثة. أخرج الجملة الفصحى فقط."

def user_message(city, sent, profile="baseline"):
    if profile == "baseline":
        instruction = (
            f"أعد كتابة الجملة التالية، المكتوبة بلهجة {baseline_city_ar[city]}، بالعربية الفصحى الحديثة "
            "مع الحفاظ على المعنى والأسماء ومستوى الأدب. اكتب الجملة الفصحى فقط بدون أي شرح."
        )
        return f"{instruction}\n\nالجملة: {sent}"
    if profile == "short": 
        return f"حوّل إلى الفصحى ({city_ar[city]}):\n{sent}"
    raise ValueError(f"Unknown prompt profile: {profile}")


def build_prompt(tok, city, sent, profile="baseline"):
    sysmsg = system if profile == "baseline" else short_system if profile == "short" else None
    if sysmsg is None:
        raise ValueError(f"Unknown prompt profile: {profile}")
    msgs = [{"role": "system", "content": sysmsg},
            {"role": "user", "content": user_message(city, sent, profile)}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


# --- evaluation-only normalisation (applied identically to hyps and refs of EVERY system) ---
_DIAC = re.compile(r"[\u064B-\u0652\u0640]")
def eval_norm(s):
    """MADAR is tokenised with spaces around punctuation; LLMs write '؟' glued to words.
    Also unify alef/yaa variants and drop diacritics/tatweel. Reported next to raw scores."""
    s = _DIAC.sub("", s)
    s = re.sub("[إأآ]", "ا", s).replace("ى", "ي")
    s = re.sub(r"\s*([،؛؟?!.,:;\"«»()])\s*", r" \1 ", s)
    return norm(s)


def clean_output(text):
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    if not lines:
        return ""
    t = " ".join(lines)
    t = re.sub(
        r"^(الفصحى|الجملة بالفصحى|الجملة الفصحى|النص الفصيح|المخرج|الجملة)\s*"
        r"(?:[:：=\-]\s*|\b)",
        "",
        t,
    )
    t = re.sub(r"\b(?:فال|الجملة الفصيحة)\s*[:：]\s*", "", t)
    t = t.strip(" \"'«»“”")
    return norm(t)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(rows, path):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")