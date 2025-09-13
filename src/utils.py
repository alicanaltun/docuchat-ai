import re, hashlib, unicodedata
import os

def _normalize_for_id(text: str) -> str:
    s = unicodedata.normalize("NFKC", text or "").strip().lower()
    return re.sub(r"\s+", " ", s)

def _slugify(text: str, max_len=40) -> str:
    s = unicodedata.normalize("NFKC", text or "")
    s = re.sub(r"[\\/:*?\"<>|]", "_", s)   # Windows yasaklı karakterler
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^0-9A-Za-z._-]", "_", s)
    s = s.strip("._-")[:max_len]
    return s or "q"

def _safe_uid(uid: str, max_len=40) -> str:
    u = re.sub(r"[^0-9A-Za-z._-]", "_", str(uid or "user"))
    return u.strip("._-")[:max_len] or "user"

def _build_eval_path(user_id, question, base_dir="evaluations"):
    os.makedirs(base_dir, exist_ok=True)
    uid = _safe_uid(user_id)
    norm = _normalize_for_id(question)
    qhash = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:10]  # sabit, kısa
    filename = f"{uid}__{qhash}.json"
    return os.path.join(base_dir, filename)