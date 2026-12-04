"""Language <-> DNA. A controlled vocabulary maps phrases to macro/micro/appearance values; the same table is used to
(1) synthesise captions from sampled characters (training data for the text->DNA model) and (2) parse text with rules (the baseline).

Honest scope: the neural model is trained on captions generated from THIS vocabulary, so it learns to combine/average these
descriptors with calibrated uncertainty; it does not understand arbitrary English. Unknown words are ignored."""
from __future__ import annotations

import re

import numpy as np

from .dna import MACROS, N_PARAMS, PARAMS, PIDX, MACRO_M, sample_appearance, micro_from_macros

APP_KEYS = ["melanin", "redness", "freckles", "stubble", "age", "oil", "hair_melanin", "lip_color"]
TARGET_DIM = N_PARAMS + len(APP_KEYS)
_APP_PRIOR = np.array([0.5, 0.4, 0.12, 0.15, 0.5, 0.5, 0.5, 0.5], np.float32)

# phrase -> macro value (macros are ~N(0,1); sex in [-1,1])
MACRO_WORDS: dict[str, tuple[str, float]] = {
    "man": ("sex", 1.0), "male": ("sex", 1.0), "masculine": ("sex", 1.0), "guy": ("sex", 1.0), "boy": ("sex", 1.0),
    "woman": ("sex", -1.0), "female": ("sex", -1.0), "feminine": ("sex", -1.0), "lady": ("sex", -1.0), "girl": ("sex", -1.0),
    "young": ("age", -1.3), "youthful": ("age", -1.3), "teenage": ("age", -1.8), "adult": ("age", 0.0), "middle-aged": ("age", 0.9), "elderly": ("age", 2.0), "old": ("age", 1.8), "aged": ("age", 1.7),
    "thin": ("weight", -1.6), "skinny": ("weight", -1.9), "slim": ("weight", -1.2), "lean": ("weight", -0.8), "stocky": ("weight", 1.2), "heavy": ("weight", 1.5), "overweight": ("weight", 1.7), "chubby": ("weight", 1.3), "obese": ("weight", 2.5),
    "muscular": ("muscle", 1.7), "athletic": ("muscle", 1.2), "buff": ("muscle", 2.0), "ripped": ("muscle", 2.2), "frail": ("muscle", -1.6), "scrawny": ("muscle", -1.4),
    "tall": ("height", 1.5), "towering": ("height", 2.4), "short": ("height", -1.5), "tiny": ("height", -2.4), "petite": ("height", -1.7),
}
# phrase -> list of (param, value) micro overrides
MICRO_WORDS: dict[str, list[tuple[str, float]]] = {
    "strong jaw": [("jaw_width", 1.6), ("chin_prominence", 0.9)], "narrow jaw": [("jaw_width", -1.6)], "wide jaw": [("jaw_width", 1.8)], "square jaw": [("jaw_width", 1.8), ("chin_length", 0.6)],
    "pointed chin": [("chin_length", 1.2), ("jaw_width", -0.8)], "weak chin": [("chin_prominence", -1.6)], "prominent chin": [("chin_prominence", 1.6)],
    "big nose": [("nose_length", 1.5), ("nose_width", 1.3)], "small nose": [("nose_length", -1.5), ("nose_width", -1.2)], "long nose": [("nose_length", 1.8)],
    "broad nose": [("nose_width", 1.8)], "narrow nose": [("nose_width", -1.6)], "button nose": [("nose_length", -1.4), ("nose_tip_up", 1.5)], "hooked nose": [("nose_bridge", 1.6), ("nose_tip_up", -1.4)],
    "full lips": [("lip_fullness", 1.8)], "thin lips": [("lip_fullness", -1.6)], "wide mouth": [("mouth_width", 1.6)], "small mouth": [("mouth_width", -1.5)],
    "big eyes": [("eye_size", 1.7)], "small eyes": [("eye_size", -1.6)], "wide-set eyes": [("eye_spacing", 1.7)], "close-set eyes": [("eye_spacing", -1.7)],
    "heavy brow": [("brow_depth", 1.8), ("brow_height", -0.8)], "high brow": [("brow_height", 1.6)], "low brow": [("brow_height", -1.6)],
    "high cheekbones": [("face_width", 1.2), ("cheek_fullness", -0.9)], "round face": [("cheek_fullness", 1.5), ("face_width", 1.2)], "narrow face": [("face_width", -1.6), ("head_width", -1.0)],
    "broad face": [("face_width", 1.7), ("head_width", 1.0)], "big ears": [("ear_size", 1.7), ("ear_out", 1.0)], "small ears": [("ear_size", -1.5)],
    "thick neck": [("neck_thickness", 1.8)], "thin neck": [("neck_thickness", -1.6)], "long neck": [("neck_length", 1.7)], "short neck": [("neck_length", -1.7)],
    "broad shoulders": [("shoulder_width", 1.8)], "narrow shoulders": [("shoulder_width", -1.6)], "wide hips": [("hip_width", 1.7)], "narrow hips": [("hip_width", -1.5)],
    "long legs": [("leg_length", 1.7)], "short legs": [("leg_length", -1.6)], "long arms": [("arm_length", 1.6)], "short arms": [("arm_length", -1.5)],
    "big hands": [("hand_size", 1.7)], "small hands": [("hand_size", -1.6)], "big feet": [("foot_size", 1.6)], "small feet": [("foot_size", -1.5)],
    "large head": [("head_width", 1.4), ("head_depth", 1.2), ("skull_height", 1.0)], "small head": [("head_width", -1.4), ("head_depth", -1.2)], "tall forehead": [("skull_height", 1.6)],
}
# phrase -> appearance override (key, value in 0..1)
APP_WORDS: dict[str, list[tuple[str, float]]] = {
    "pale": [("melanin", 0.08)], "fair-skinned": [("melanin", 0.15)], "light-skinned": [("melanin", 0.2)], "tan": [("melanin", 0.45)], "olive-skinned": [("melanin", 0.5)],
    "brown-skinned": [("melanin", 0.72)], "dark-skinned": [("melanin", 0.9)],
    "freckled": [("freckles", 0.9)], "bearded": [("stubble", 1.0)], "stubbled": [("stubble", 0.6)], "clean-shaven": [("stubble", 0.0)],
    "ruddy": [("redness", 0.9)], "wrinkled": [("age", 0.9)], "weathered": [("age", 0.85), ("redness", 0.7)],
    "blond": [("hair_melanin", 0.05)], "red-haired": [("hair_melanin", 0.2)], "brown-haired": [("hair_melanin", 0.55)], "dark-haired": [("hair_melanin", 0.9)],
}
_MOD = {"very": 1.35, "extremely": 1.6, "slightly": 0.55, "somewhat": 0.65}
_ALL = {**{k: ("M", v) for k, v in MACRO_WORDS.items()}, **{k: ("m", v) for k, v in MICRO_WORDS.items()}, **{k: ("a", v) for k, v in APP_WORDS.items()}}
_PHRASES = sorted(_ALL, key=lambda s: -len(s))


def _tokenise(text: str) -> str:
    return " " + re.sub(r"[^a-z\- ]", " ", text.lower()).replace("-aged", "-aged") + " "


def parse(text: str) -> tuple[np.ndarray, dict, dict]:
    """Rule baseline -> (dna[N_PARAMS], appearance dict, info{matched, macros, confidence per param})."""
    t = _tokenise(text)
    macros = {m: 0.0 for m in MACROS}; micro: dict[str, float] = {}; app: dict[str, float] = {}; matched = []
    taken = [False] * len(t)
    for ph in _PHRASES:
        for mt in re.finditer(r"(?<![a-z\-])" + re.escape(ph) + r"(?![a-z\-])", t):
            if any(taken[mt.start():mt.end()]):
                continue
            for i in range(mt.start(), mt.end()):
                taken[i] = True
            pre = t[:mt.start()].split()[-1:] or [""]
            mod = _MOD.get(pre[0], 1.0)
            kind, val = _ALL[ph]
            matched.append(ph)
            if kind == "M":
                macros[val[0]] = val[1] * (mod if val[0] != "sex" else 1.0)
            elif kind == "m":
                for k, x in val:
                    micro[k] = x * mod
            else:
                for k, x in val:
                    app[k] = float(np.clip(x * (mod if k in ("freckles", "stubble", "age", "redness") else 1.0), 0, 1))
    if "bearded" in matched and macros["sex"] == 0:
        macros["sex"] = 0.8
    dna = micro_from_macros(macros)
    for k, x in micro.items():
        i = PIDX[k]
        dna[i] = x if abs(x) >= abs(dna[i]) or np.sign(x) != np.sign(dna[i]) else dna[i]
    dna = np.clip(dna, -3, 3).astype(np.float32)
    ap = dict(zip(APP_KEYS, _APP_PRIOR.tolist())); ap.update(app)
    if macros["age"] and "age" not in app:
        ap["age"] = float(np.clip(0.5 + 0.28 * macros["age"], 0, 1))
    return dna, ap, {"matched": matched, "macros": macros}


def target_vector(dna, app: dict) -> np.ndarray:
    return np.concatenate([np.asarray(dna, np.float32), np.array([app[k] for k in APP_KEYS], np.float32)])


def split_target(y) -> tuple[np.ndarray, dict]:
    y = np.asarray(y, np.float32)
    return np.clip(y[:N_PARAMS], -3, 3), {k: float(np.clip(v, 0, 1)) for k, v in zip(APP_KEYS, y[N_PARAMS:])}


# -- caption synthesis ---------------------------------------------------------------------------------------
def _closest(table: dict, key_fn, value: float) -> str | None:
    best, bd = None, 9.0
    for ph, v in table.items():
        d = abs(key_fn(v) - value)
        if d < bd:
            best, bd = ph, d
    return best if bd < 0.75 else None


def caption(dna: np.ndarray, macros: np.ndarray, app: dict, rng: np.random.Generator) -> str:
    """Describe a sampled character with the controlled vocabulary (random subset, random order, optional modifiers)."""
    parts: list[str] = []
    mac = dict(zip(MACROS, macros.tolist()))
    def pick(macro, thresh=0.7):
        cands = [(ph, v[1]) for ph, v in MACRO_WORDS.items() if v[0] == macro and abs(v[1] - mac[macro]) < 0.8 and abs(v[1]) >= thresh]
        return rng.choice([c[0] for c in cands]) if cands else None
    for m in ("age", "weight", "muscle", "height"):
        if rng.random() < 0.75:
            w = pick(m)
            if w:
                parts.append(w)
    # micro extremes
    order = np.argsort(-np.abs(dna))
    nm = 0
    for i in order:
        if nm >= 3 or abs(dna[i]) < 1.35 or rng.random() < 0.3:
            continue
        pn = PARAMS[i]
        cands = [ph for ph, lst in MICRO_WORDS.items() if lst[0][0] == pn and np.sign(lst[0][1]) == np.sign(dna[i]) and abs(lst[0][1] - dna[i]) < 1.1]
        if cands:
            parts.append(str(rng.choice(cands))); nm += 1
    if app["melanin"] < 0.2 and rng.random() < 0.8: parts.append("pale")
    elif app["melanin"] > 0.82 and rng.random() < 0.8: parts.append("dark-skinned")
    elif 0.65 < app["melanin"] < 0.82 and rng.random() < 0.6: parts.append("brown-skinned")
    if app["freckles"] > 0.6 and rng.random() < 0.8: parts.append("freckled")
    if app["stubble"] > 0.8 and rng.random() < 0.9: parts.append("bearded")
    elif app["stubble"] < 0.05 and mac["sex"] > 0.3 and rng.random() < 0.3: parts.append("clean-shaven")
    if app["age"] > 0.8 and rng.random() < 0.6: parts.append("wrinkled")
    if app["hair_melanin"] < 0.1 and rng.random() < 0.7: parts.append("blond")
    elif app["hair_melanin"] > 0.85 and rng.random() < 0.5: parts.append("dark-haired")
    rng.shuffle(parts)
    noun = "man" if mac["sex"] > 0.3 else "woman" if mac["sex"] < -0.3 else "person"
    if rng.random() < 0.85 and noun != "person":
        noun = str(rng.choice(["man", "male", "guy"] if noun == "man" else ["woman", "female", "lady"]))
    pre = []
    for w in parts:
        mod = ""
        if w in MACRO_WORDS and abs(MACRO_WORDS[w][1]) > 1.9 and rng.random() < 0.3: mod = "very "
        pre.append(mod + w)
    sep = rng.choice([", ", " and ", " "])
    head = (sep.join(pre) + " " + noun).strip() if rng.random() < 0.7 else f"a {noun}, " + ", ".join(pre)
    head = head.rstrip(", ")
    if head.startswith("a "):
        return head
    return ("an " if head[0] in "aeiou" else "a ") + head
