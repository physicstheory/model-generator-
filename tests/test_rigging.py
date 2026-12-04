import numpy as np
from meshforge import mesh as M, rigging as R


def humanoid() -> M.Mesh:
    """Blocky T-pose humanoid built from primitives, height 1.0, standing on y=0, facing +Z."""
    def b(sx, sy, sz, x, y, z):
        m = M.box((sx, sy, sz), 3); m.vertices = m.vertices + np.array([x, y, z]); return m
    parts = [b(.22, .30, .12, 0, .62, 0), b(.12, .14, .12, 0, .90, 0), b(.08, .08, .08, 0, .83, 0),   # torso, head, neck
             b(.09, .5, .09, .09, .26, 0), b(.09, .5, .09, -.09, .26, 0)]                              # legs
    parts += [b(.36, .08, .08, .30, .78, 0), b(.36, .08, .08, -.30, .78, 0)]                           # arms (T-pose)
    m = M.combine(parts)
    lo, hi = m.bounds(); m.vertices[:, 1] -= lo[1]
    return m


def test_classify_and_blueprint_biped():
    m = humanoid()
    bp = R.blueprint(m, "biped")
    assert R.validate(bp) == []
    names = {j["name"] for j in bp["joints"]}
    assert {"Hips", "Head", "L_UpperArm", "R_Foot"} <= names
    left = next(j for j in bp["joints"] if j["name"] == "L_UpperArm")["head"]
    right = next(j for j in bp["joints"] if j["name"] == "R_UpperArm")["head"]
    assert left[0] > 0 > right[0]
    assert bp["pose_assumption"] == "t_pose"
    # all joints inside (or near) the bounding box
    lo, hi = m.bounds()
    for j in bp["joints"]:
        assert (np.array(j["head"]) >= lo - 0.05).all() and (np.array(j["head"]) <= hi + 0.05).all()


def test_skin_weights_isolate_limbs():
    m = humanoid()
    bp = R.blueprint(m, "biped")
    idx, w, names = R.skin_weights(m, bp)
    assert np.allclose(w.sum(1), 1, atol=1e-5)
    # rotating the left upper arm (and its children) must move left-arm vertices, not the right arm / legs / head
    J = {j["name"]: j for j in bp["joints"]}
    th = np.radians(60); c, s = np.cos(th), np.sin(th)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    moved = np.linalg.norm(R.pose_vertices(m, bp, idx, w, {"L_UpperArm": Rz}) - m.vertices, axis=1)
    v = m.vertices
    left_arm = (v[:, 0] > 0.2) & (v[:, 1] > 0.72) & (v[:, 1] < 0.84)
    right_arm = (v[:, 0] < -0.2) & (v[:, 1] > 0.72) & (v[:, 1] < 0.84)
    legs = v[:, 1] < 0.4
    head = v[:, 1] > 0.88
    assert moved[left_arm].mean() > 0.05
    assert moved[right_arm].max() < 1e-3 and moved[legs].max() < 1e-3 and moved[head].max() < 1e-3


def test_other_archetypes_validate_and_skin():
    for m, arch in ((M.box((1.0, 0.5, 0.4), 3), "quadruped"), (M.cylinder(0.1, 1.0, 16), "chain"), (M.box((.5, .5, .5), 2), "prop")):
        bp = R.blueprint(m, arch)
        assert R.validate(bp) == []
        idx, w, names = R.skin_weights(m, bp)
        assert idx.max() < len(names) and np.isfinite(w).all()


def test_edit_and_recompute():
    bp = R.blueprint(humanoid(), "biped")
    next(j for j in bp["joints"] if j["name"] == "Head")["head"][1] += 0.02
    R.recompute_tails(bp)
    neck = next(j for j in bp["joints"] if j["name"] == "Neck")
    assert abs(neck["tail"][1] - next(j for j in bp["joints"] if j["name"] == "Head")["head"][1]) < 1e-6
