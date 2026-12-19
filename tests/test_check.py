"""Check (BUILD_PLAN_CHECK.md): the verdicts on made-up people with known truth (tests/check_synth.py). The real
failures the checks were tuned on (a start picture with four arms, a bare picture of another person, arms held
differently under a sleeve, an open sleeve on a finished figure) are described in BUILD_PLAN_CHECK.md's Status and
kept here as made-up cases."""
from __future__ import annotations

import numpy as np

import check_synth as S
from studio.engine.check import common as C, picture as CP, pose as CO, render as CR


def test_a_plainly_right_start_picture_passes():
    img, o = S.person()
    r = CP.judge(img, o)
    assert r["verdict"] == "pass", r["reasons"]
    assert r["counts"]["arms_by_arcs"] == [1, 1] and r["counts"]["arms_by_rows"] == [1, 1]


def test_four_arms_are_a_redo_by_two_measures_that_agree():
    img, o = S.person(extra_arms=True)            # the case of a start picture that drew each sleeve twice
    r = CP.judge(img, o)
    assert r["verdict"] == "redo"
    assert r["checks"]["extra_limbs"]["verdict"] == "redo"
    assert r["counts"]["arms_by_arcs"] == [2, 2] and r["counts"]["arms_by_rows"] == [2, 2]


def test_arms_on_the_body_and_legs_together_are_redone():
    r = CP.judge(*S.person(arm_deg=4))
    assert r["checks"]["arms_clear"]["verdict"] == "redo"
    r = CP.judge(*S.person(legs_apart=-30))
    assert r["checks"]["legs_apart"]["verdict"] == "redo"


def test_touching_the_frame_needs_the_points_to_agree_for_a_redo():
    # the outline reaches the bottom (a sole), the feet's points 2 % clear of it: a look
    img, o = S.person(shift=(0.0, 980 - 80 - 819 - 3 + 0.0))
    r = CP.judge(img, o)
    assert r["checks"]["in_frame"]["verdict"] == "look", r["reasons"]
    # the feet's points past the frame too: the person is cut, a redo
    img, o = S.person(shift=(0.0, 110.0))
    r = CP.judge(img, o)
    assert r["checks"]["in_frame"]["verdict"] == "redo", r["reasons"]


def test_an_unreadable_picture_is_look_never_pass():
    img, o = S.person()
    o = dict(o, pts=None, people=[], conf=0.0)
    r = CP.judge(img, C._judge_readable(o))
    assert r["verdict"] == "look" and r["readable"] is False


def test_numbers_say_how_they_were_got():
    r = CP.judge(*S.person())
    N = r["numbers"]
    assert N["heads_tall"]["how"] == "estimated" and N["heads_tall"]["colour"] == "amber"
    assert N["arm_angle_left_deg"]["how"] == "measured" and N["arm_angle_left_deg"]["colour"] == "cyan"
    assert abs(N["arm_angle_left_deg"]["value"] - 30.0) < 0.5


def test_pose_under_a_sleeve_is_strict_and_bare_arms_are_not():
    a, oa = S.person(arm_deg=30, sleeves=True)
    b, ob = S.person(arm_deg=34, sleeves=True)     # the case of a dressed picture holding its arms differently
    r = CO.compare(a, oa, b, ob)
    assert r["verdict"] == "redo" and r["worst_joint"].startswith("shoulder")
    assert abs(r["joints"]["shoulder_left"]["angle_difference_deg"]["value"] - 4.0) < 0.3
    b, ob = S.person(arm_deg=31, sleeves=True)
    assert CO.compare(a, oa, b, ob)["verdict"] == "pass"
    a, oa = S.person(arm_deg=30)
    b, ob = S.person(arm_deg=34)
    assert CO.compare(a, oa, b, ob)["verdict"] != "redo"      # no sleeve: 4 degrees is not worth a redo


def test_same_person_needs_two_measures_for_a_redo():
    a, oa = S.person(face_skin=(0.45, 0.32, 0.25))
    b, ob = S.person(face_skin=(0.85, 0.7, 0.62))  # the same face shape, a much lighter face: one measure only
    sp = C.same_person(a, oa, b, ob)
    assert sp["verdict"] == "look"
    b2, ob2 = S.person(face_skin=(0.45, 0.32, 0.25))
    ob2["face"] = ob2["face"] * [1.0, 1.25] - [0, 0.25 * ob2["face"][:, 1].mean()]   # another face's shape
    ob2["face"][::7] += 9.0
    sp = C.same_person(b, ob, b2, ob2)
    assert sp["verdict"] == "redo"


def _mark_face(img, o, lip=None, hair=None):
    """Places the points the look reads (upper lip, cheeks, forehead, chin) inside the drawn face and paints a
    moustache or hair there, so the truth is known."""
    F = o["face"]
    c = F[:, :2].mean(axis=0)
    w = float(np.hypot(*(F[234] - F[454])))
    for k, d in {2: (0, 0.18), 0: (0, 0.30), 98: (-0.10, 0.18), 37: (-0.10, 0.30), 327: (0.10, 0.18),
                 267: (0.10, 0.30), 205: (-0.25, 0.05), 425: (0.25, 0.05), 50: (-0.25, -0.02), 280: (0.25, -0.02),
                 10: (0, -0.45), 152: (0, 0.62)}.items():
        F[k] = c + np.array(d) * w
    r = int(0.06 * w)
    if lip is not None:
        for a, b in C.LIP_BAND:
            m = (0.5 * (F[a] + F[b])).astype(int)
            img[m[1] - r:m[1] + r, m[0] - r:m[0] + r] = lip
    if hair is not None:
        up = F[10] - F[152]
        up = up / np.hypot(*up)
        m = (F[10] + up * 0.12 * w).astype(int)
        img[m[1] - 3 * r:m[1] + 3 * r, m[0] - 4 * r:m[0] + 4 * r] = hair
    return img, o


def test_a_moustache_lost_and_the_hair_changed_is_not_the_same_person():
    skin = (0.78, 0.6, 0.5)
    a, oa = _mark_face(*S.person(face_skin=skin), lip=(0.25, 0.22, 0.2), hair=(0.55, 0.55, 0.55))
    b, ob = _mark_face(*S.person(face_skin=skin), lip=None, hair=(0.35, 0.22, 0.12))
    sp = C.same_person(a, oa, b, ob)
    assert sp["upper_lip_difference"]["value"] > 0.08 and sp["hair_colour_difference"]["value"] > 0.08
    assert sp["verdict"] == "redo"
    c, oc = _mark_face(*S.person(face_skin=skin), lip=None, hair=(0.55, 0.55, 0.55))
    assert C.same_person(a, oa, c, oc)["verdict"] == "look"                    # the moustache alone: one measure
    d, od = _mark_face(*S.person(face_skin=skin), lip=(0.25, 0.22, 0.2), hair=(0.55, 0.55, 0.55))
    assert C.same_person(a, oa, d, od)["verdict"] == "pass"


def test_similarity_fit_recovers_a_known_transform():
    rng = np.random.default_rng(3)
    src = rng.uniform(0, 100, (12, 2))
    a = np.radians(7)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = 1.3 * src @ R.T + [5, -8]
    s, R2, t = CR.similarity(src, dst)
    assert abs(s - 1.3) < 1e-6 and np.allclose(R2, R) and np.allclose(t, [5, -8])


def test_render_finds_an_open_sleeve_and_passes_a_right_one():
    p, op = S.person(sleeves=True)
    st, ost = S.person(sleeves=True, scale=0.8, shift=(20, 40))
    assert CR.compare(st, ost, p, op, 1.8)["verdict"] == "pass"
    st, ost = S.person(sleeves=True, scale=0.8, shift=(20, 40), bare_forearm="left")
    r = CR.compare(st, ost, p, op, 1.8)
    assert r["verdict"] == "redo"
    assert r["parts"]["left forearm"]["verdict"] == "redo"
    assert r["parts"]["right forearm"]["verdict"] == "pass"


def test_render_names_a_small_hole_both_readings_agree_on():
    # a coat with a hole a few cm across in the torso's cloth: a small share of the part, a look all the same
    p, op = S.person(sleeves=True)
    st, ost = S.person(sleeves=True)
    yy, xx = np.mgrid[0:st.shape[0], 0:st.shape[1]]
    c = np.asarray(op["pts"][S.pp.L_HIP, :2] * 0.5 + op["pts"][S.pp.R_SH, :2] * 0.5)
    disc = np.hypot(xx - c[0], yy - c[1]) <= 14
    st = st.copy()
    st[disc] = (0.78, 0.6, 0.5)
    cls = ost["classes"].copy()
    cls[disc] = [0, 0, 1, 0, 0, 0]
    ost = dict(ost, classes=cls)
    r = CR.compare(st, ost, p, op, 1.8)
    assert r["parts"]["torso"]["verdict"] == "look", r["reasons"]
    assert any("hole" in x for x in r["reasons"])


def test_render_surface_reads_colour_key_and_detail():
    # M13: the same person drawn twice reads the same surface; a still whose cloth is tinted toward the green key
    # reads the key on both readings (hue and plain colour), a redo; the colour reading is measured, part by part
    p, op = S.person(sleeves=True, cloth=(0.3, 0.1, 0.12))
    st, ost = S.person(sleeves=True, cloth=(0.3, 0.1, 0.12))
    r = CR.compare(st, ost, p, op, 1.8, surface_check=True, key="green")
    assert r["surface"]["torso"]["colour_de"]["value"] < 2 and r["surface"]["torso"]["verdict"] == "pass"
    assert r["surface"]["torso"]["colour_de"]["how"] == "measured"
    g, og = S.person(sleeves=True, cloth=(0.12, 0.45, 0.2))
    r = CR.compare(g, og, p, op, 1.8, surface_check=True, key="green")
    assert r["surface"]["torso"]["verdict"] == "redo"
    assert r["surface"]["torso"]["key_share"]["hue"]["value"] > 0.5
    assert r["verdict"] == "redo"


def test_portrait_reads_tilt_shut_eye_and_open_mouth():
    # M14: on the made-up person's face mesh, a known tilt reads as that tilt; a shut eye and an open mouth are
    # named, each with its own verdict; numbers say how they were got
    from studio.engine.check import portrait as PT
    img, o = S.person()
    F = np.asarray(o["face"], float).copy()
    for a, b in ((33, 133), (263, 362)):                     # the made-up mesh puts each eye at one point: give it
        c0 = F[a].copy()                                      # corners 12 px apart (outer corners outward)
        out = -1 if a == 33 else 1
        F[a], F[b] = c0 + [6 * out, 0], c0 - [6 * out, 0]
    for up, dn, a, b in ((159, 145, 33, 133), (160, 144, 33, 133), (386, 374, 263, 362), (385, 380, 263, 362)):
        wdt = np.linalg.norm(F[a] - F[b])                    # the made-up mesh's eyes opened to 0.3 of their width
        m = 0.5 * (F[up] + F[dn])
        F[up], F[dn] = m - [0, 0.15 * wdt], m + [0, 0.15 * wdt]
    o = dict(o, face=F)
    r = PT.judge(img, o)
    assert r["readable"] and r["checks"]["eyes"]["verdict"] == "pass"
    c = F.mean(0)
    a = np.radians(9.0)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    o2 = dict(o, face=(F - c) @ R.T + c)
    r2 = PT.judge(img, o2)
    assert abs(abs(r2["portrait"]["tilted_deg"]["value"]) - abs(r["portrait"]["tilted_deg"]["value"]) - 9.0) < 0.5
    assert r2["checks"]["tilted"]["verdict"] == "look"
    F3 = F.copy()
    for up, dn in ((159, 145), (160, 144), (386, 374), (385, 380)):
        m = 0.5 * (F3[up] + F3[dn])
        F3[up] = F3[dn] = m                                  # both lids closed on both eyes
    F3[14] = F3[13] + 0.3 * (F3[291] - F3[61])[::-1] * np.array([0, 1])   # the lips apart: a third of the width
    r3 = PT.judge(img, dict(o, face=F3))
    assert r3["checks"]["eyes"]["verdict"] == "redo"
    assert r3["checks"]["mouth"]["verdict"] in ("look", "redo")
    assert r3["portrait"]["tilted_deg"]["how"] == "measured"
    assert PT.judge(img, dict(o, face=None))["verdict"] == "look"
