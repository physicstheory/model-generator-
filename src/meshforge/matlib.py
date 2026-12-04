"""Procedural PBR material library. Every material is a function of per-texel 3D position, normal, curvature, AO and UV,
so detail is seamless across UV islands and scales with texture resolution. Output per texel: albedo, roughness,
metallic, height (relief for the normal map), and emissive-free."""
from __future__ import annotations

import numpy as np

# -- noise ------------------------------------------------------------------------------------
def _h(ix, iy, iz, seed):
    h = (ix * 374761393 + iy * 668265263 + iz * 1274126177 + seed * 1442695041) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
    h ^= h >> 16
    return (h & 0xFFFF).astype(np.float32) / 65535.0


def noise3(p: np.ndarray, seed: int = 0) -> np.ndarray:
    """Smooth value noise in [0,1]. p: (N,3)."""
    i = np.floor(p).astype(np.int64); f = (p - i).astype(np.float32); u = f * f * (3 - 2 * f)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (u[:, 0] if dx else 1 - u[:, 0]) * (u[:, 1] if dy else 1 - u[:, 1]) * (u[:, 2] if dz else 1 - u[:, 2])
                out = out + w * _h(i[:, 0] + dx, i[:, 1] + dy, i[:, 2] + dz, seed)
    return out


def fbm(p: np.ndarray, octaves: int = 5, freq: float = 1.0, seed: int = 0, gain: float = 0.5, aniso=(1, 1, 1)) -> np.ndarray:
    q = p * np.array(aniso, np.float32) * freq
    tot, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        tot = tot + amp * noise3(q, seed + o * 17); norm += amp; amp *= gain; q = q * 2.03 + 11.7
    return tot / norm


def voronoi(p: np.ndarray, freq: float = 1.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(F1, F2) distances to nearest feature points, in cell units."""
    q = p * freq; i = np.floor(q).astype(np.int64); f = q - i
    d1 = np.full(len(p), 9.0, np.float32); d2 = d1.copy()
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                c = i + np.array([dx, dy, dz])
                pt = np.stack([_h(c[:, 0], c[:, 1], c[:, 2], seed + k) for k in (1, 2, 3)], 1) + np.array([dx, dy, dz])
                d = np.linalg.norm(pt - f, axis=1).astype(np.float32)
                new1 = d < d1
                d2 = np.where(new1, d1, np.minimum(d2, d)); d1 = np.where(new1, d, d1)
    return d1, d2


def smooth(x, a, b):
    t = np.clip((x - a) / max(b - a, 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def _mix(a, b, t):
    return a * (1 - t[:, None]) + b * t[:, None]


# -- context ------------------------------------------------------------------------------------
class Ctx:
    """Shared inputs for a material evaluation."""
    def __init__(self, pos, nrm, uv, ao, curv, up, height, plan, scale=1.0, wear=0.5, dirt=0.5, relief=1.0, seed=0):
        self.pos, self.nrm, self.uv, self.ao, self.curv, self.up, self.hgt = pos, nrm, uv, ao, curv, up, height
        self.plan, self.scale, self.wear_k, self.dirt_k, self.relief, self.seed = plan, scale, wear, dirt, relief, seed
        lo, hi = pos.min(0), pos.max(0)
        self.size = float(max((hi - lo).max(), 1e-6))
        self.attr = {}
        self.p = (pos - lo) / self.size  # normalised object coords, 0..1 on the longest side
        self.axis = int(np.argmax(hi - lo))  # long axis, used for grain direction

    def zone_color(self, name, default):
        z = self.plan.get("zones", {}).get(name, {})
        return np.array(z.get("color", default), np.float32)

    def zone_val(self, name, key, default):
        return float(self.plan.get("zones", {}).get(name, {}).get(key, default))


def _masks(c: Ctx):
    """Soft zone masks with noisy boundaries (so wear/dirt never looks like a clean geometric threshold)."""
    n_lo = fbm(c.p, 4, 14 * c.scale, c.seed + 3)
    n_hi = fbm(c.p, 3, 70 * c.scale, c.seed + 4)
    edge = smooth(c.curv + (n_hi - 0.5) * 0.55, 1 - 0.55 * c.wear_k - 0.05, 1.0 - 0.4 * c.wear_k + 0.08) * (c.wear_k > 0)
    crev = smooth(0.62 - c.ao + (n_lo - 0.5) * 0.35, 0.05, 0.35) * min(1.0, 0.4 + c.dirt_k)
    top = smooth(c.up + (n_lo - 0.5) * 0.3, 0.55, 0.9) * c.dirt_k
    return edge.astype(np.float32), crev.astype(np.float32), top.astype(np.float32), n_lo, n_hi


def _finish(c: Ctx, base_col, base_r, base_m, height, extra_dirt=None):
    """Apply the plan's zones (edge wear / crevice dirt / exposed top) on top of a material's base layers."""
    edge, crev, top, n_lo, n_hi = _masks(c)
    col = base_col.copy(); rough = base_r.copy(); metal = base_m.copy(); h = height.copy()
    ct = c.zone_color("exposed_top", None) if "exposed_top" in c.plan.get("zones", {}) else None
    if ct is not None:
        col = _mix(col, np.broadcast_to(ct, col.shape) * (0.85 + 0.3 * n_lo[:, None]), top * 0.8)
    cc = c.zone_color("crevice", [40, 32, 26])
    col = _mix(col, np.broadcast_to(cc, col.shape) * (0.75 + 0.5 * n_hi[:, None]), crev)
    rough = rough + crev * (c.zone_val("crevice", "roughness", 0.95) - rough) * 0.8
    ce = c.zone_color("edge_wear", [200, 200, 200])
    chip = edge * smooth(n_hi, 0.35, 0.65)  # chipped, not uniform
    col = _mix(col, np.broadcast_to(ce, col.shape) * (0.9 + 0.2 * n_hi[:, None]), chip)
    rough = rough + chip * (c.zone_val("edge_wear", "roughness", 0.35) - rough)
    metal = metal + chip * (c.zone_val("edge_wear", "metallic", metal.mean() if len(metal) else 0) - metal) * (1 if "edge_wear" in c.plan.get("zones", {}) and "metallic" in c.plan["zones"]["edge_wear"] else 0)
    h = h - chip * 0.25  # chips are recessed
    return col, rough, metal, h


def _base(c: Ctx):
    b = c.plan.get("base", {})
    return np.array(b.get("color", [128, 128, 128]), np.float32), float(b.get("roughness", 0.6)), float(b.get("metallic", 0.0))


# -- materials ------------------------------------------------------------------------------------
def wood(c: Ctx):
    col, r, m = _base(c)
    ax = c.axis; o = [i for i in range(3) if i != ax]
    q = c.p * 1.0
    warp = fbm(c.p, 3, 3 * c.scale, c.seed + 1) * 0.35
    d = np.sqrt((q[:, o[0]] - 0.5 + warp * 0.3) ** 2 + (q[:, o[1]] - 0.5 + warp * 0.3) ** 2) * 38 * c.scale
    rings = 0.5 + 0.5 * np.sin(d * 6.283 + fbm(c.p, 2, 9 * c.scale, c.seed + 2) * 5)
    an = [1, 1, 1]; an[ax] = 0.04
    fibre = fbm(c.p, 4, 180 * c.scale, c.seed + 5, aniso=tuple(an))
    pores = smooth(noise3(c.p * np.array([320, 320, 320], np.float32) * c.scale * np.array([1 if i != ax else .06 for i in range(3)], np.float32), c.seed + 6), 0.78, 0.95)
    dark = col * 0.58; light = np.minimum(col * 1.18, 255)
    base_col = _mix(dark[None].repeat(len(rings), 0), light[None].repeat(len(rings), 0), (rings * 0.65 + fibre * 0.35))
    base_col = base_col * (1 - 0.35 * pores[:, None])
    rough = np.clip(r + (fibre - 0.5) * 0.25 + pores * 0.15, 0.2, 1)
    height = (fibre * 0.5 + rings * 0.25 - pores * 0.6) * 0.5
    return base_col, rough.astype(np.float32), np.zeros(len(rings), np.float32), height.astype(np.float32)


def metal(c: Ctx):
    col, r, m = _base(c)
    ax = c.axis
    an = [1, 1, 1]; an[ax] = 0.03
    brushed = fbm(c.p, 4, 260 * c.scale, c.seed + 1, aniso=tuple(an))
    macro = fbm(c.p, 3, 5 * c.scale, c.seed + 2)
    sc = smooth(noise3(c.p * np.array([90, 90, 90], np.float32) * c.scale * np.array([1 if i != ax else .02 for i in range(3)], np.float32), c.seed + 3), 0.9, 0.97)  # scratches
    base_col = _mix(np.broadcast_to(col * 0.9, (len(brushed), 3)).copy(), np.broadcast_to(np.minimum(col * 1.12, 255), (len(brushed), 3)).copy(), macro * 0.5 + brushed * 0.5)
    base_col = base_col * (1 - 0.15 * sc[:, None]) + 25 * sc[:, None]
    rough = np.clip(r + (brushed - 0.5) * 0.18 + sc * 0.15 + (macro - 0.5) * 0.1, 0.05, 1)
    height = (brushed * 0.12 - sc * 0.3)
    return base_col, rough.astype(np.float32), np.full(len(brushed), max(m, 1.0), np.float32), height.astype(np.float32)


def stone(c: Ctx):
    col, r, m = _base(c)
    big = fbm(c.p, 5, 6 * c.scale, c.seed + 1); grain = fbm(c.p, 3, 120 * c.scale, c.seed + 2)
    f1, f2 = voronoi(c.p, 9 * c.scale, c.seed + 3)
    crack = smooth(0.06 - (f2 - f1), 0, 0.06) * smooth(fbm(c.p, 2, 4, c.seed + 4), 0.45, 0.6)
    spec = smooth(noise3(c.p * 400 * c.scale, c.seed + 5), 0.82, 0.95)
    base_col = _mix(np.broadcast_to(col * 0.78, (len(big), 3)).copy(), np.broadcast_to(np.minimum(col * 1.15, 255), (len(big), 3)).copy(), big * 0.6 + grain * 0.4)
    base_col = base_col * (1 - 0.65 * crack[:, None]) + 22 * spec[:, None]
    rough = np.clip(r + (grain - 0.5) * 0.3 + crack * 0.2 - spec * 0.25, 0.2, 1)
    height = big * 0.6 + grain * 0.25 - crack * 1.2
    return base_col, rough.astype(np.float32), np.zeros(len(big), np.float32), height.astype(np.float32)


def leather(c: Ctx):
    col, r, m = _base(c)
    f1, f2 = voronoi(c.p, 160 * c.scale, c.seed + 1)
    cells = smooth(f2 - f1, 0.0, 0.25)  # raised grain cells with creases between
    wr = fbm(c.p, 4, 12 * c.scale, c.seed + 2)
    base_col = np.broadcast_to(col, (len(f1), 3)).copy() * (0.78 + 0.3 * cells[:, None]) * (0.9 + 0.2 * wr[:, None])
    rough = np.clip(r + (1 - cells) * 0.18 - (wr - 0.5) * 0.1, 0.2, 1)
    return base_col, rough.astype(np.float32), np.zeros(len(f1), np.float32), (cells * 0.5 + wr * 0.3).astype(np.float32)


def fabric(c: Ctx):
    col, r, m = _base(c)
    u, v = c.uv[:, 0] * 220 * c.scale, c.uv[:, 1] * 220 * c.scale
    weave = 0.5 + 0.25 * np.sin(u * 6.283) * np.sin(v * 6.283) + 0.25 * np.sin(u * 6.283 + v * 6.283 * 0.5) * 0.5
    fib = fbm(c.p, 3, 300 * c.scale, c.seed + 1); macro = fbm(c.p, 3, 7 * c.scale, c.seed + 2)
    base_col = np.broadcast_to(col, (len(u), 3)).copy() * (0.72 + 0.4 * weave[:, None]) * (0.9 + 0.2 * macro[:, None]) * (0.95 + 0.1 * fib[:, None])
    return base_col, np.clip(r + (fib - 0.5) * 0.1, 0.5, 1).astype(np.float32), np.zeros(len(u), np.float32), (weave * 0.7 + fib * 0.2).astype(np.float32)


def plastic(c: Ctx):
    col, r, m = _base(c)
    peel = fbm(c.p, 3, 180 * c.scale, c.seed + 1); macro = fbm(c.p, 3, 4, c.seed + 2)
    base_col = np.broadcast_to(col, (len(peel), 3)).copy() * (0.96 + 0.08 * macro[:, None])
    return base_col, np.clip(r + (peel - 0.5) * 0.12, 0.1, 1).astype(np.float32), np.zeros(len(peel), np.float32), (peel * 0.08).astype(np.float32)


def painted(c: Ctx):
    col, r, m = _base(c)
    peel = fbm(c.p, 3, 120 * c.scale, c.seed + 1); macro = fbm(c.p, 4, 5 * c.scale, c.seed + 2)
    base_col = np.broadcast_to(col, (len(peel), 3)).copy() * (0.92 + 0.16 * macro[:, None])
    return base_col, np.clip(r + (peel - 0.5) * 0.14, 0.15, 1).astype(np.float32), np.zeros(len(peel), np.float32), (peel * 0.12).astype(np.float32)


def concrete(c: Ctx):
    col, r, m = _base(c)
    big = fbm(c.p, 5, 8 * c.scale, c.seed + 1); fine = fbm(c.p, 3, 150 * c.scale, c.seed + 2)
    f1, _ = voronoi(c.p, 70 * c.scale, c.seed + 3); pits = smooth(0.18 - f1, 0, 0.18) * smooth(noise3(c.p * 20, c.seed + 4), 0.55, 0.7)
    base_col = np.broadcast_to(col, (len(big), 3)).copy() * (0.78 + 0.35 * big[:, None]) * (0.92 + 0.16 * fine[:, None]) * (1 - 0.55 * pits[:, None])
    return base_col, np.clip(r + (fine - 0.5) * 0.2 + pits * 0.1, 0.4, 1).astype(np.float32), np.zeros(len(big), np.float32), (big * 0.4 + fine * 0.25 - pits).astype(np.float32)


def generic(c: Ctx):
    col, r, m = _base(c)
    macro = fbm(c.p, 4, 5 * c.scale, c.seed + 1); fine = fbm(c.p, 4, 90 * c.scale, c.seed + 2)
    base_col = np.broadcast_to(col, (len(macro), 3)).copy() * (0.88 + 0.24 * macro[:, None]) * (0.95 + 0.1 * fine[:, None])
    return base_col, np.clip(r + (fine - 0.5) * 0.2, 0.05, 1).astype(np.float32), np.full(len(macro), m, np.float32), (fine * 0.3).astype(np.float32)



def skin(c: Ctx):
    """Human skin. plan["skin"] = {tone: [r,g,b], redness, freckles, age (0..1), stubble (0..1), lip: [r,g,b], brow: [r,g,b], oil}.
    Region masks come from per-vertex attributes (c.attr): lips, brow, cheek, nose, ear, forehead, beard, eye. Units are metres via c.size."""
    sk = c.plan.get("skin", {})
    tone = np.array(sk.get("tone", [198, 150, 124]), np.float32); redness = float(sk.get("redness", 0.35)); age = float(sk.get("age", 0.2))
    freckles = float(sk.get("freckles", 0.0)); stubble = float(sk.get("stubble", 0.0)); oil = float(sk.get("oil", 0.5))
    lipc = np.array(sk.get("lip", tone * np.array([0.82, 0.55, 0.58])), np.float32); browc = np.array(sk.get("brow", [58, 42, 32]), np.float32)
    A = c.attr; g = lambda k: A.get(k, np.zeros(len(c.p), np.float32))
    m = c.size  # one unit of c.p is `size` metres
    F = lambda cell_m: m / cell_m / c.scale  # noise frequency (per p-unit) for a feature of `cell_m` metres
    macro = fbm(c.p, 4, 3.0 * c.scale, c.seed + 1)                      # blotchy tone, ~30 cm
    mid = fbm(c.p, 3, F(0.03), c.seed + 2)                               # ~3 cm mottling
    pore = fbm(c.p, 2, F(0.0016), c.seed + 3)                            # ~1.6 mm micro-relief
    vor, vor2 = voronoi(c.p, F(0.0022), c.seed + 4)                      # pore cell structure
    cell = smooth(vor2 - vor, 0.0, 0.35)                                 # ridges between cells
    col = np.broadcast_to(tone, (len(macro), 3)).copy() * (0.92 + 0.16 * macro[:, None]) * (0.96 + 0.08 * mid[:, None])
    # blood flow: cheeks, nose, ears, knuckle-ish areas are redder; lips take their own colour
    flush = np.clip(0.35 * g("cheek") + 0.5 * g("nose") + 0.55 * g("ear"), 0, 1) * redness
    col = _mix(col, col * np.array([1.12, 0.78, 0.74], np.float32), flush * (0.6 + 0.4 * mid))
    col = _mix(col, np.broadcast_to(lipc, col.shape) * (0.9 + 0.2 * mid[:, None]), np.clip(g("lips") * 1.4, 0, 1))
    # under-eye / socket shading (veins show through thin skin)
    col = _mix(col, col * np.array([0.78, 0.74, 0.82], np.float32), np.clip(g("eye"), 0, 1) * 0.55)
    # freckles / sun spots
    if freckles > 0:
        fv, _ = voronoi(c.p, F(0.004), c.seed + 9)
        spot = smooth(0.22 - fv * 0.5 + (fbm(c.p, 2, F(0.02), c.seed + 8) - 0.5) * 0.3, 0.0, 0.12) * np.clip(0.4 * g("cheek") + 0.8 * g("nose") + 0.15 * (c.up > 0.5), 0, 1) * freckles
        col = _mix(col, col * np.array([0.72, 0.58, 0.46], np.float32), spot)
    # eyebrows: dense dark hair texture on the brow mask
    hair = smooth(fbm(c.p, 2, F(0.0012), c.seed + 11), 0.35, 0.7)
    col = _mix(col, np.broadcast_to(browc, col.shape) * (0.8 + 0.4 * pore[:, None]), np.clip(g("brow") * (0.55 + 0.45 * hair), 0, 1))
    # stubble / beard shadow
    if stubble > 0:
        st = smooth(fbm(c.p, 1, F(0.0008), c.seed + 13) + (pore - 0.5) * 0.3, 0.45 - 0.2 * stubble, 0.75) * g("beard") * stubble
        col = _mix(col, col * 0.52 + np.array([6, 5, 6], np.float32), st * 0.8)
    # ageing: wrinkle lines (ridged noise) on forehead / eye corners / mouth, plus age spots and slight desaturation
    w = np.abs(fbm(c.p, 3, F(0.03), c.seed + 15, aniso=(1, 5, 1)) - 0.5) * 2
    wr = (1 - smooth(w, 0.0, 0.18)) * np.clip(g("forehead") * 0.9 + g("eye") * 0.8 + g("lips") * 0.0 + g("cheek") * 0.25, 0, 1) * age
    col = _mix(col, col * np.array([0.78, 0.7, 0.68], np.float32), wr * 0.5)
    gray = col.mean(1, keepdims=True); col = col + (gray - col) * 0.18 * age
    # roughness: oily T-zone is glossy, lips glossy, cheeks/body satin, aged skin drier
    rough = 0.52 - 0.14 * oil * np.clip(g("nose") + 0.6 * g("forehead"), 0, 1) - 0.2 * g("lips") + 0.1 * age + (pore - 0.5) * 0.12 - 0.05 * cell
    height = (-(1 - cell) * 0.35 + (pore - 0.5) * 0.45 - wr * 0.9 - np.clip(g("lips"), 0, 1) * 0.15 * (fbm(c.p, 2, F(0.002), c.seed + 17) - 0.5)).astype(np.float32)
    height *= 0.6 + 0.4 * (1 - np.clip(g("lips"), 0, 1) * 0.5)
    return col.astype(np.float32), np.clip(rough, 0.08, 0.9).astype(np.float32), np.zeros(len(macro), np.float32), height


MATERIALS = {"skin": skin, "wood": wood, "metal": metal, "stone": stone, "leather": leather, "fabric": fabric, "plastic": plastic, "painted": painted, "concrete": concrete, "generic": generic}


def shade(c: Ctx, material: str):
    fn = MATERIALS.get(material, generic)
    col, rough, metal_, height = fn(c)
    if material == "skin":  # no wear/dirt zones on skin
        return np.clip(col, 0, 255), np.clip(rough, 0.03, 1), np.asarray(metal_, np.float32), height
    col, rough, metal_, height = _finish(c, col, rough, np.asarray(metal_, np.float32), height)
    return np.clip(col, 0, 255), np.clip(rough, 0.03, 1), np.clip(metal_, 0, 1), height
