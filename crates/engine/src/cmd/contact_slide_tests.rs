//! `joint.reach` with `slide` on the two-arm probe of idea 28 (research `touch-joint/gen.py`): a jaw
//! J whose round sleeve pushes a handle H along H's straight edge, or pushes H's round catch, each
//! on its own hinge. The angles H turns to are worked out by hand here, from the distance the reply
//! says it held.

use cad_geom::det::DetMath;
use serde_json::Value;
use solidcraft_derive::json;
use solidcraft_geom::prelude::*;
use solidcraft_kernel::api::record::Vec3;

use super::tests::{place, run};
use crate::Session;

pub(super) const G: f64 = 0.001;
pub(super) const RS: f64 = 5.0;
pub(super) const RC: f64 = 4.0;
/// J's hinge, H's hinge, the sleeve's and the catch's centres at the build, and H's edge (x).
pub(super) const A: (f64, f64) = (40.0, -40.0);
pub(super) const B: (f64, f64) = (49.001, 30.0);
pub(super) const S0: (f64, f64) = (40.0, 0.0);
pub(super) const K0: (f64, f64) = (49.001, -6.0);
pub(super) const FACE_X: f64 = 45.001;

/// What the probe has besides J and H.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Extra {
    None,
    /// A grounded pin r 2 just right of H's right edge (a contact set of its own with H).
    Stop,
    /// A bump r 1 on J's sleeve, 1.001 from H's edge.
    Bump,
    /// A pin r 2 on top of J's sleeve (z 4..8), in a round pocket r 3 of a plate Cup (z 4.5..8) fixed
    /// to H, 0.001 from the pocket's wall on +x; J and Cup are the only contact set.
    Cup,
    /// The probe mirrored in y, J's arm 6 wide (x 36..42): clear of H's catch while the sleeve rides
    /// round it onto H's edge, the catch's round met before the edge it runs on into.
    Mirror,
    /// A hole r 1 drilled across H from edge to edge (along x, at y 20, z 2), through the edge J's
    /// sleeve slides on and the one opposite, through neither of H's flat faces.
    Holed,
}

/// The centre of Cup's pocket, in H's (and Cup's) build frame, and the pocket's and the pin's radii.
pub(super) const POCKET: (f64, f64) = (39.001, 0.0);
pub(super) const RP: f64 = 3.0;
pub(super) const RPIN: f64 = 2.0;

pub(super) fn probe(extra: Extra) -> Session {
    let mut s = Session::default();
    let r = |s: &mut Session, cmd: &str, p: Value| {
        run(s, cmd, p);
    };
    r(&mut s, "component.create", json!({"name": "Base"}));
    r(&mut s, "solid.box", json!({"length": 120, "width": 110, "height": 4, "corner": [-20, -60, -10], "operation": "new", "body_name": "BaseB"}));
    r(&mut s, "component.activate", json!({"component": 0}));
    r(&mut s, "occurrence.ground", json!({"occurrence": "Base:1", "grounded": true}));
    r(&mut s, "component.create", json!({"name": "J"}));
    let mirror = extra == Extra::Mirror;
    // y, and a box's lower y with its width, in the probe as built.
    let my = |y: f64| if mirror { -y } else { y };
    let low = |y: f64, w: f64| if mirror { -(y + w) } else { y };
    let arm = if mirror { 6 } else { 8 };
    r(
        &mut s,
        "solid.box",
        json!({"length": arm, "width": 40, "height": 4, "corner": [36, low(-40.0, 40.0), 0], "operation": "new", "body_name": "JawB"}),
    );
    let join = |x: f64, y: f64, radius: f64, body: &str| json!({"radius": radius, "height": 4, "base": [x, my(y), 0], "axis": [0, 0, 1], "operation": "join", "targets": [body]});
    r(&mut s, "solid.cylinder", join(40.0, -40.0, 4.0, "JawB"));
    r(&mut s, "solid.cylinder", join(S0.0, S0.1, RS, "JawB"));
    if extra == Extra::Bump {
        r(&mut s, "solid.cylinder", join(43.0, 4.5, 1.0, "JawB"));
    }
    if extra == Extra::Cup {
        r(
            &mut s,
            "solid.cylinder",
            json!({"radius": RPIN, "height": 4, "base": [S0.0, S0.1, 4], "axis": [0, 0, 1], "operation": "join", "targets": ["JawB"]}),
        );
    }
    r(&mut s, "component.activate", json!({"component": 0}));
    r(&mut s, "component.create", json!({"name": "H"}));
    r(
        &mut s,
        "solid.box",
        json!({"length": 8, "width": 40, "height": 4, "corner": [FACE_X, low(-6.0, 40.0), 0], "operation": "new", "body_name": "HandleB"}),
    );
    r(&mut s, "solid.cylinder", join(K0.0, K0.1, RC, "HandleB"));
    if extra == Extra::Holed {
        r(
            &mut s,
            "solid.cylinder",
            json!({"radius": 1, "height": 12, "base": [FACE_X - 2.0, 20, 2], "axis": [1, 0, 0], "operation": "cut", "targets": ["HandleB"]}),
        );
    }
    r(&mut s, "component.activate", json!({"component": 0}));
    if extra == Extra::Stop {
        r(&mut s, "component.create", json!({"name": "Stop"}));
        r(
            &mut s,
            "solid.cylinder",
            json!({"radius": 2, "height": 4, "base": [55.002, 10, 0], "axis": [0, 0, 1], "operation": "new", "body_name": "StopB"}),
        );
        r(&mut s, "component.activate", json!({"component": 0}));
        r(&mut s, "occurrence.ground", json!({"occurrence": "Stop:1", "grounded": true}));
    }
    if extra == Extra::Cup {
        r(&mut s, "component.create", json!({"name": "Cup"}));
        r(&mut s, "solid.box", json!({"length": 18, "width": 16, "height": 3.5, "corner": [30, -8, 4.5], "operation": "new", "body_name": "CupB"}));
        r(
            &mut s,
            "solid.cylinder",
            json!({"radius": RP, "height": 3.5, "base": [POCKET.0, POCKET.1, 4.5], "axis": [0, 0, 1], "operation": "cut", "targets": ["CupB"]}),
        );
        r(&mut s, "component.activate", json!({"component": 0}));
    }
    let hinge = |b: &str, (x, y): (f64, f64), name: &str| json!({"type": "revolute", "a": "Base", "b": b, "at": {"occurrence": "Base", "point": [x, my(y), 0], "z": [0, 0, 1]}, "name": name});
    r(&mut s, "joint.as_built", hinge("J", A, "HJ"));
    r(&mut s, "joint.as_built", hinge("H", B, "HH"));
    if extra == Extra::Cup {
        r(&mut s, "joint.as_built", json!({"type": "rigid", "a": "H", "b": "Cup", "name": "HC"}));
        r(&mut s, "contact.create", json!({"occurrences": ["J", "Cup"], "name": "JC"}));
    } else {
        r(&mut s, "contact.create", json!({"occurrences": ["J", "H"], "name": "JH"}));
    }
    if extra == Extra::Stop {
        r(&mut s, "contact.create", json!({"occurrences": ["H", "Stop"], "name": "HS"}));
    }
    r(&mut s, "contact.enable_sets", json!({"enabled": true}));
    s
}

pub(super) fn rot((x, y): (f64, f64), (ox, oy): (f64, f64), deg: f64) -> (f64, f64) {
    let (sn, c) = deg.to_radians().det_sin_cos();
    let (dx, dy) = (x - ox, y - oy);
    (ox + dx * c - dy * sn, oy + dx * sn + dy * c)
}

pub(super) fn sleeve(tj: f64) -> (f64, f64) {
    rot(S0, A, tj)
}

/// The sleeve centre's distance from H's edge plane (positive on the sleeve's side), J at `tj`° and
/// H at `th`°.
pub(super) fn face_dist(tj: f64, th: f64) -> f64 {
    let n = (-th.to_radians().det_cos(), -th.to_radians().det_sin());
    let (c, p) = (sleeve(tj), rot((FACE_X, 0.0), B, th));
    (c.0 - p.0) * n.0 + (c.1 - p.1) * n.1
}

/// Where the sleeve's foot on H's edge is, as H's own y (the edge runs from y -6 up).
fn contact_along(tj: f64, th: f64) -> f64 {
    rot(sleeve(tj), B, -th).1
}

pub(super) fn bisect(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    let low = f(lo) > 0.0;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if (f(mid) > 0.0) == low {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// H's angle keeping the sleeve centre `d` off its edge plane, J at `tj`.
pub(super) fn th_edge(tj: f64, d: f64) -> f64 {
    bisect(|th| face_dist(tj, th) - d, -60.0, 60.0)
}

/// H's angle with the catch `d` from the sleeve, J at `tj`, on the branch nearest `near`.
pub(super) fn th_catch(tj: f64, d: f64, near: f64) -> f64 {
    th_round(tj, K0, d, near)
}

/// H's angle with its point `k` (build frame) `d` from the sleeve centre, J at `tj`, on the branch
/// nearest `near`.
pub(super) fn th_round(tj: f64, k: (f64, f64), d: f64, near: f64) -> f64 {
    let f = |th: f64| {
        let (a, b) = (sleeve(tj), rot(k, B, th));
        (a.0 - b.0).det_hypot(a.1 - b.1) - d
    };
    let mut best = f64::NAN;
    for k in -900..300 {
        let lo = f64::from(k) / 10.0;
        if (f(lo) > 0.0) != (f(lo + 0.1) > 0.0) {
            let r = bisect(f, lo, lo + 0.1);
            if best.is_nan() || (r - near).abs() < (best - near).abs() {
                best = r;
            }
        }
    }
    best
}

/// A joint's value in degrees, as joint.list gives it.
pub(super) fn value(s: &mut Session, joint: &str) -> f64 {
    let l = run(s, "joint.list", json!({"quiet": true}));
    l["joints"]
        .as_array()
        .and_then(|js| js.iter().find(|j| j["name"] == joint))
        .map_or(f64::NAN, |j| j["values"][0]["value"].as_f64().unwrap_or(f64::NAN))
}

/// `joint.reach` of the sleeve centre to where J at `tj`° has it, with `extra` params.
fn reach(s: &mut Session, tj: f64, extra: Value) -> Value {
    let at = place(s, "J", Vec3::new(S0.0, S0.1, 2.0));
    let to = sleeve(tj);
    let mut p = json!({"occurrence": "J", "at": [at.x, at.y, at.z], "point": [to.0, to.1, 2.0]});
    if let (Some(p), Some(extra)) = (p.as_object_mut(), extra.as_object()) {
        p.extend(extra.clone());
    }
    run(s, "joint.reach", p)
}

/// Nothing of any contact set passes into anything, by the full check.
pub(super) fn clear(s: &mut Session) {
    let c = run(s, "contact.check", json!({}));
    assert_eq!(c["collisions"].as_array().map(Vec::len), Some(0), "{c}");
}

/// The distance of `occ`'s point `p` from H's straight edge `x` (H's own), the side away from H's material
/// positive when `left`.
fn from_edge(s: &Session, occ: &str, p: (f64, f64), x: f64, left: bool) -> f64 {
    let c = place(s, occ, Vec3::new(p.0, p.1, 0.0));
    let (a, b) = (place(s, "H", Vec3::new(x, 0.0, 0.0)), place(s, "H", Vec3::new(x, 10.0, 0.0)));
    let (u, w) = (b - a, c - a);
    let side = (u.x * w.y - u.y * w.x) / u.len();
    if left { side } else { -side }
}

fn held(r: &Value) -> &Vec<Value> {
    r["slid"]["held"].as_array().unwrap_or_else(|| panic!("no touch held: {r}"))
}

#[test]
fn the_hand_values_are_the_probes() {
    assert!((th_edge(-20.0, RS + G) - 24.169061).abs() < 1e-6);
    assert!((th_catch(20.0, RS + RC + G, -24.6) - -22.40752869753635).abs() < 1e-9);
}

#[test]
fn a_sleeve_slides_on_the_edge_pushing_the_handle() {
    let mut s = probe(Extra::None);
    for tj in [-4.0, -8.0, -12.0, -16.0, -20.0] {
        let r = reach(&mut s, tj, json!({"slide": true}));
        assert_eq!(r["reached"], true, "{tj}: {r}");
        assert!(r.get("stopped_by_contact").is_none_or(Value::is_null), "{tj}: {r}");
        let h = held(&r);
        assert_eq!(h.len(), 1, "{r}");
        assert_eq!((h[0]["on"].as_str(), h[0]["by"].as_str()), (Some("edge"), Some("arc")), "{r}");
        let d = h[0]["distance"].as_f64().unwrap_or(f64::NAN);
        // What `touches` measures where it stopped: the radius and a gap in the touch band.
        assert!(d > RS && d < RS + 1e-3, "{d}");
        // J where it was sent, H where the held distance has it, and the distance as held.
        let (hj, hh) = (value(&mut s, "HJ"), value(&mut s, "HH"));
        assert!((hj - tj).abs() < 1e-6, "{hj}");
        assert!((hh - th_edge(hj, d)).abs() < 1e-5, "{tj}: H at {hh}, by hand {}", th_edge(hj, d));
        assert!((from_edge(&s, "J", S0, FACE_X, true) - d).abs() < 1e-6);
        clear(&mut s);
    }
    // Against the hand value for the probe's own gap: the held gap only moves it a little.
    let hh = value(&mut s, "HH");
    assert!((hh - 24.169061).abs() < 0.05, "{hh}");
}

#[test]
fn a_sleeve_slides_on_the_edge_of_a_handle_drilled_across() {
    let mut s = probe(Extra::Holed);
    for tj in [-4.0, -8.0, -12.0, -16.0, -20.0] {
        let r = reach(&mut s, tj, json!({"slide": true}));
        assert_eq!(r["reached"], true, "{tj}: {r}");
        assert!(r.get("stopped_by_contact").is_none_or(Value::is_null), "{tj}: {r}");
        let h = held(&r);
        assert_eq!(h.len(), 1, "{r}");
        assert_eq!((h[0]["on"].as_str(), h[0]["by"].as_str()), (Some("edge"), Some("arc")), "{r}");
        let d = h[0]["distance"].as_f64().unwrap_or(f64::NAN);
        assert!(d > RS && d < RS + 1e-3, "{d}");
        let (hj, hh) = (value(&mut s, "HJ"), value(&mut s, "HH"));
        assert!((hj - tj).abs() < 1e-6, "{hj}");
        assert!((hh - th_edge(hj, d)).abs() < 1e-5, "{tj}: H at {hh}, by hand {}", th_edge(hj, d));
        assert!((from_edge(&s, "J", S0, FACE_X, true) - d).abs() < 1e-6);
        clear(&mut s);
    }
    let hh = value(&mut s, "HH");
    assert!((hh - 24.169061).abs() < 0.05, "{hh}");
}

#[test]
fn a_sleeve_pushes_the_round_catch() {
    let mut s = probe(Extra::None);
    let tj2 = 22.0;
    let th2 = th_catch(tj2, RS + RC + G, -24.6);
    run(&mut s, "contact.enable_sets", json!({"enabled": false}));
    run(&mut s, "joint.drive", json!({"joint": "HJ", "value": tj2}));
    run(&mut s, "joint.drive", json!({"joint": "HH", "value": th2}));
    run(&mut s, "contact.enable_sets", json!({"enabled": true}));
    clear(&mut s);
    for tj in [21.0, 20.0] {
        let before = value(&mut s, "HH");
        let r = reach(&mut s, tj, json!({"slide": true}));
        assert_eq!(r["reached"], true, "{tj}: {r}");
        let h = held(&r);
        assert_eq!((h[0]["on"].as_str(), h[0]["by"].as_str()), (Some("arc"), Some("arc")), "{r}");
        let d = h[0]["distance"].as_f64().unwrap_or(f64::NAN);
        assert!(d > RS + RC && d < RS + RC + 1e-3, "{d}");
        let (hj, hh) = (value(&mut s, "HJ"), value(&mut s, "HH"));
        assert!((hj - tj).abs() < 1e-6, "{hj}");
        let hand = th_catch(hj, d, before);
        assert!((hh - hand).abs() < 1e-5, "{tj}: H at {hh}, by hand {hand}");
        let (a, b) = (place(&s, "J", Vec3::new(S0.0, S0.1, 0.0)), place(&s, "H", Vec3::new(K0.0, K0.1, 0.0)));
        assert!((a.dist(b) - d).abs() < 1e-6);
        clear(&mut s);
    }
}

#[test]
fn a_slide_goes_on_from_a_round_onto_the_edge_it_runs_into() {
    // Mirrored, J and H turn the other way: at -tj and -th where the probe has tj and th.
    // (Today's slide: a step that rides the curve goes on across where the two run into each other.)
    crate::cmd::motion::contact_ride::counts::curves(false);
    let mut s = probe(Extra::Mirror);
    let tj2 = 22.0;
    let mut th = th_catch(tj2, RS + RC + G, -24.6);
    run(&mut s, "contact.enable_sets", json!({"enabled": false}));
    run(&mut s, "joint.drive", json!({"joint": "HJ", "value": -tj2}));
    run(&mut s, "joint.drive", json!({"joint": "HH", "value": -th}));
    run(&mut s, "contact.enable_sets", json!({"enabled": true}));
    clear(&mut s);
    let mut kinds = Vec::new();
    for tj in [21.0, 19.0, 17.0, 15.0, 13.0, 11.0] {
        let at = place(&s, "J", Vec3::new(S0.0, S0.1, 2.0));
        let to = sleeve(tj);
        let r = run(&mut s, "joint.reach", json!({"occurrence": "J", "at": [at.x, at.y, at.z], "point": [to.0, -to.1, 2.0], "slide": true}));
        clear(&mut s);
        let h = held(&r);
        let (on, d) = (h[0]["on"].as_str().unwrap_or_default().to_string(), h[0]["distance"].as_f64().unwrap_or(f64::NAN));
        let (hj, hh) = (-value(&mut s, "HJ"), -value(&mut s, "HH"));
        // On the catch the centres are held apart; on the edge the sleeve's centre is held off it.
        let hand = if on == "arc" { th_catch(hj, d, th) } else { th_edge(hj, d) };
        assert!((hh - hand).abs() < 1e-5, "{tj}: H at {hh}, by hand {hand}: {r}");
        th = hh;
        if r["slid"].get("stopped_by_feature_end").is_some() {
            // Where the catch runs into the edge (H's own -x from its centre), short of the target.
            assert_eq!(r["reached"], false, "{r}");
            let k = place(&s, "H", Vec3::new(K0.0, -K0.1, 0.0));
            let c = place(&s, "J", Vec3::new(S0.0, S0.1, 0.0));
            let x = place(&s, "H", Vec3::new(K0.0 - 1.0, -K0.1, 0.0)) - k;
            assert!(((c - k).normalized().map_or(0.0, |u| u.dot(x)) - 1.0).abs() < 1e-6, "{r}");
            kinds.push("end".to_string());
        } else {
            assert_eq!(r["reached"], true, "{tj}: {r}");
            assert!((hj - tj).abs() < 1e-6, "{hj}");
            kinds.push(on);
        }
    }
    assert_eq!(kinds, ["arc", "arc", "arc", "end", "edge", "edge"], "{kinds:?}");
}

/// How far clear of H the sleeve starts at the seam: inside the touch band, so a reach stops at once.
const TOUCHING: f64 = 1e-5;

/// Where the sleeve's centre is, in H's own frame (not mirrored), [`TOUCHING`] clear of H with the
/// touch `along` mm along H's outline from where the catch runs on into H's edge: on the catch before
/// it (< 0), on the edge past it (> 0).
fn at_seam(along: f64) -> (f64, f64) {
    if along < 0.0 {
        let (d, turn) = (RS + RC + TOUCHING, -along / RC);
        (K0.0 - d * turn.det_cos(), K0.1 - d * turn.det_sin())
    } else {
        (FACE_X - RS - TOUCHING, K0.1 + along)
    }
}

#[test]
fn a_slide_goes_on_from_a_hair_either_side_of_where_a_round_runs_into_an_edge() {
    // Where a step ends at the end of the catch, the touch is a hair short of the edge or past it,
    // by however the last digits fall: from each, the next step goes on along the edge.
    // (Today's slide: a step that rides the curve goes on across where the two run into each other.)
    crate::cmd::motion::contact_ride::counts::curves(false);
    for along in [-1e-7, -1e-8, -1e-9, -1e-10, 0.0, 1e-10, 1e-9, 1e-8, 1e-7] {
        // J and H (as in the probe not mirrored) with the sleeve's centre there.
        let p = at_seam(along);
        let rb = (p.0 - B.0).det_hypot(p.1 - B.1);
        let tj = bisect(|tj| (sleeve(tj).0 - B.0).det_hypot(sleeve(tj).1 - B.1) - rb, 0.0, 40.0);
        let c = sleeve(tj);
        let th = ((c.1 - B.1).det_atan2(c.0 - B.0) - (p.1 - B.1).det_atan2(p.0 - B.0)).to_degrees();
        let mut s = probe(Extra::Mirror);
        run(&mut s, "contact.enable_sets", json!({"enabled": false}));
        run(&mut s, "joint.drive", json!({"joint": "HJ", "value": -tj}));
        run(&mut s, "joint.drive", json!({"joint": "HH", "value": -th}));
        run(&mut s, "contact.enable_sets", json!({"enabled": true}));
        clear(&mut s);
        let d = from_edge(&s, "J", S0, FACE_X, true);
        assert!((d - RS - TOUCHING).abs() < 1e-9, "{along}: {d}");
        let at = place(&s, "J", Vec3::new(S0.0, S0.1, 2.0));
        let to = sleeve(tj - 2.0);
        let r = run(&mut s, "joint.reach", json!({"occurrence": "J", "at": [at.x, at.y, at.z], "point": [to.0, -to.1, 2.0], "slide": true}));
        clear(&mut s);
        // It stopped where it started, and slid from there.
        assert_eq!(r["reached"], true, "{along}: {r}");
        let h = held(&r);
        assert_eq!(h.len(), 1, "{along}: {r}");
        assert_eq!(h[0]["on"].as_str(), Some("edge"), "{along}: {r}");
        let d = h[0]["distance"].as_f64().unwrap_or(f64::NAN);
        let (hj, hh) = (-value(&mut s, "HJ"), -value(&mut s, "HH"));
        assert!((hj - (tj - 2.0)).abs() < 1e-6, "{along}: {hj}");
        assert!((hh - th_edge(hj, d)).abs() < 1e-5, "{along}: H at {hh}, by hand {}", th_edge(hj, d));
    }
}

#[test]
fn away_from_contact_sliding_changes_nothing() {
    for tj in [5.0, -0.0001] {
        let (mut on, mut off) = (probe(Extra::None), probe(Extra::None));
        let r_on = reach(&mut on, tj, json!({"slide": true}));
        let r_off = reach(&mut off, tj, json!({}));
        assert_eq!(r_on, r_off);
        assert!(r_on.get("slid").is_none(), "{r_on}");
    }
}

#[test]
fn with_sliding_off_the_reply_is_as_without_the_switch() {
    let (mut a, mut b) = (probe(Extra::None), probe(Extra::None));
    let (ra, rb) = (reach(&mut a, -8.0, json!({})), reach(&mut b, -8.0, json!({"slide": false})));
    assert!(ra["stopped_by_contact"].is_object(), "{ra}");
    assert_eq!(ra, rb);
    assert_eq!(serde_json::to_string(&ra).ok(), serde_json::to_string(&rb).ok());
    assert!(ra.get("slid").is_none(), "{ra}");
}

#[test]
fn a_slide_stops_where_the_edge_ends() {
    // (Today's slide; a ride's twin is in the contact ride tests.)
    crate::cmd::motion::contact_ride::counts::curves(false);
    let mut s = probe(Extra::None);
    let r = reach(&mut s, -35.0, json!({"slide": true}));
    assert_eq!(r["reached"], false, "{r}");
    let ends = r["slid"]["stopped_by_feature_end"].as_array().map(|n| n.iter().filter_map(Value::as_str).map(str::to_string).collect::<Vec<_>>());
    assert_eq!(ends.as_ref().map(Vec::len), Some(2), "{r}");
    assert!(r["stopped_by_contact"].is_object(), "{r}");
    let d = held(&r)[0]["distance"].as_f64().unwrap_or(f64::NAN);
    // Where the foot of the sleeve reaches the end of the edge (H's y -6), by hand.
    let end = bisect(|tj| contact_along(tj, th_edge(tj, d)) + 6.0, -25.0, -35.0);
    let hj = value(&mut s, "HJ");
    assert!((hj - end).abs() < 1e-4, "stopped at {hj}, the edge ends at {end}");
    clear(&mut s);
    // The next step goes on from there into nothing.
    let next = reach(&mut s, -35.0, json!({"slide": true}));
    clear(&mut s);
    assert!(value(&mut s, "HJ") <= hj + 1e-9, "{next}");
}

#[test]
fn a_slide_stops_where_nothing_is_left_free() {
    let mut s = probe(Extra::Stop);
    let r = reach(&mut s, -20.0, json!({"slide": true}));
    assert_eq!(r["reached"], false, "{r}");
    let free = &r["slid"]["nothing_left_free"];
    let names: Vec<&str> = free.as_array().map(|n| n.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
    assert!(names.len() == 2 && names.iter().any(|n| n.starts_with("Stop")) && names.iter().any(|n| n.starts_with('H')), "{r}");
    assert!(r["stopped_by_contact"].is_object(), "{r}");
    // H stopped against the pin, the sleeve still against H's edge.
    let pin = from_edge(&s, "Stop", (55.002, 10.0), 53.001, false);
    assert!(pin > 2.0 && pin < 2.0 + 1e-3, "{pin}");
    let sleeve_gap = from_edge(&s, "J", S0, FACE_X, true) - RS;
    assert!(sleeve_gap > 0.0 && sleeve_gap < 1e-3, "{sleeve_gap}");
    assert!(value(&mut s, "HH") > 0.0);
    clear(&mut s);
}

#[test]
fn a_second_touch_of_the_parts_held_takes_over_the_push() {
    // (Today's slide; a ride's twin is in the contact ride tests.)
    crate::cmd::motion::contact_ride::counts::curves(false);
    let mut s = probe(Extra::Bump);
    let r = reach(&mut s, -20.0, json!({"slide": true}));
    // The bump met H's edge with the sleeve on it: it is held too, and J pushes H on by it, the
    // sleeve let go of (the reply lists only the bump).
    assert_eq!(r["reached"], true, "{r}");
    assert_eq!(held(&r).len(), 1, "{r}");
    assert_eq!((held(&r)[0]["by"].as_str(), held(&r)[0]["on"].as_str()), (Some("arc"), Some("edge")), "{r}");
    // The bump ends at its distance off H's edge; the sleeve clear of it.
    let (sleeve, bump) = (from_edge(&s, "J", S0, FACE_X, true), from_edge(&s, "J", (43.0, 4.5), FACE_X, true));
    assert!(bump - 1.0 > 0.0 && bump - 1.0 < 1e-3, "{bump}");
    let d = held(&r)[0]["distance"].as_f64().unwrap_or(f64::NAN);
    assert!((bump - d).abs() < 1e-4, "{bump} {d}");
    assert!(sleeve > RS, "{sleeve}");
    assert!((value(&mut s, "HJ") + 20.0).abs() < 1e-6);
    clear(&mut s);
}

#[test]
fn a_pin_slides_round_inside_a_pocket() {
    let mut s = probe(Extra::Cup);
    clear(&mut s);
    for tj in [-2.0, -3.5, -5.0] {
        let before = value(&mut s, "HH");
        let r = reach(&mut s, tj, json!({"slide": true}));
        assert_eq!(r["reached"], true, "{tj}: {r}");
        let h = held(&r);
        assert_eq!((h[0]["on"].as_str(), h[0]["by"].as_str()), (Some("concave"), Some("arc")), "{r}");
        // Convex in concave: the centres are the pocket's radius less the pin's less the gap apart.
        let d = h[0]["distance"].as_f64().unwrap_or(f64::NAN);
        assert!(d < RP - RPIN && d > RP - RPIN - 1e-3, "{d}");
        let (hj, hh) = (value(&mut s, "HJ"), value(&mut s, "HH"));
        assert!((hj - tj).abs() < 1e-6, "{hj}");
        let hand = th_round(hj, POCKET, d, before);
        assert!((hh - hand).abs() < 1e-5, "{tj}: H at {hh}, by hand {hand}");
        assert!(hh > before, "{hh}");
        let (a, b) = (place(&s, "J", Vec3::new(S0.0, S0.1, 0.0)), place(&s, "H", Vec3::new(POCKET.0, POCKET.1, 0.0)));
        assert!((a.dist(b) - d).abs() < 1e-6);
        clear(&mut s);
    }
    // From about -5.6 the pin is further from H's hinge than the pocket lets it be: the hold's loop
    // can't close past there, and that stops it.
    let r = reach(&mut s, -8.0, json!({"slide": true}));
    assert_eq!(r["reached"], false, "{r}");
    assert!(r["slid"]["stopped_by_held_loop"].is_array() && r["stopped_by_contact"].is_object(), "{r}");
    let hj = value(&mut s, "HJ");
    assert!(hj < -5.0 && hj > -6.0, "{hj}");
    clear(&mut s);
}

/// The probe with a grounded foil 0.05 thick far off in a contact set with H: spaced evenly at an
/// eightieth of a millimetre, the slide's drive of a step from J at 0° to -20° would take some 10000
/// positions, more than one drive may take (4096); spaced by how far the parts really move (the held
/// pair by a quarter of the foil), some 3000, and the test lets a drive check 1000. The step slides as
/// far as they allow, says so, and the next goes on from there; riding the curve (curves on) needs no
/// samples.
#[test]
fn a_slide_past_the_contact_check_budget_goes_as_far_as_it_allows_and_on_from_there() {
    use crate::cmd::motion::contact_ride::counts;
    for curves in [false, true] {
        let mut s = probe(Extra::None);
        run(&mut s, "component.activate", json!({"component": 0}));
        run(&mut s, "component.create", json!({"name": "Foil"}));
        run(&mut s, "solid.box", json!({"length": 20, "width": 0.05, "height": 4, "corner": [-80, 80, 0], "operation": "new", "body_name": "FoilB"}));
        run(&mut s, "component.activate", json!({"component": 0}));
        run(&mut s, "occurrence.ground", json!({"occurrence": "Foil:1", "grounded": true}));
        run(&mut s, "contact.create", json!({"occurrences": ["H", "Foil"], "name": "HF"}));
        counts::curves(curves);
        counts::checks(Some(1000));
        let (mut hj, mut budgeted, mut steps) = (value(&mut s, "HJ"), 0, 0);
        let last = loop {
            let r = reach(&mut s, -20.0, json!({"slide": true}));
            steps += 1;
            clear(&mut s);
            let now = value(&mut s, "HJ");
            if r["reached"] == true {
                break r;
            }
            assert!(r["stopped_by_budget"]["budget"] == "samples" && r["slid"]["held"].is_array(), "{curves} step {steps}: {r}");
            assert!(r["stopped_by_contact"].is_null() && r["slid"]["stopped_by_held_loop"].is_null(), "{r}");
            assert!(now < hj - 0.1, "{curves} step {steps}: J from {hj} to {now}: {r}");
            assert!(steps < 8, "{curves} step {steps}: {r}");
            (hj, budgeted) = (now, budgeted + 1);
        };
        counts::curves(true);
        counts::checks(None);
        assert!(curves || budgeted > 0, "the slide's drive needed no more than one drive may take");
        // J where it was sent, H where the held distance has it.
        let d = held(&last)[0]["distance"].as_f64().unwrap_or(f64::NAN);
        let (hj, hh) = (value(&mut s, "HJ"), value(&mut s, "HH"));
        assert!((hj + 20.0).abs() < 1e-6 && (hh - th_edge(hj, d)).abs() < 1e-5, "{curves}: J {hj}, H {hh}, by hand {}: {last}", th_edge(hj, d));
    }
}

/// [`a_slide_past_the_contact_check_budget_goes_as_far_as_it_allows_and_on_from_there`] as a drag's
/// frames do it, with `frame_checks` of 300 and the drive's own budget left as it is: the drive to the
/// edge and the slide's drives together check no more than that, and a step stops short saying the
/// frame stopped it; the steps after go on and end where one step does. Riding the curve checks no
/// positions: one step. Over the limit a step may go only by the drive running when it ran out, until it
/// has a clear position past its start: its first stretch and the halvings of the even spacing's some
/// 10000 positions down to one, 15 checks at most.
#[test]
fn a_slide_in_frames_of_few_contact_checks_goes_on_frame_by_frame() {
    use crate::cmd::motion::contact_ride::counts;
    for curves in [false, true] {
        let mut s = probe(Extra::None);
        run(&mut s, "component.activate", json!({"component": 0}));
        run(&mut s, "component.create", json!({"name": "Foil"}));
        run(&mut s, "solid.box", json!({"length": 20, "width": 0.05, "height": 4, "corner": [-80, 80, 0], "operation": "new", "body_name": "FoilB"}));
        run(&mut s, "component.activate", json!({"component": 0}));
        run(&mut s, "occurrence.ground", json!({"occurrence": "Foil:1", "grounded": true}));
        run(&mut s, "contact.create", json!({"occurrences": ["H", "Foil"], "name": "HF"}));
        counts::curves(curves);
        counts::take_checked();
        let (mut hj, mut framed, mut steps, mut most) = (value(&mut s, "HJ"), 0, 0, 0);
        let last = loop {
            let r = reach(&mut s, -20.0, json!({"slide": true, "frame_checks": 300}));
            steps += 1;
            most = most.max(counts::take_checked());
            clear(&mut s);
            let now = value(&mut s, "HJ");
            if r["reached"] == true {
                break r;
            }
            assert!(r["stopped_by_budget"]["budget"] == "frame" && r["slid"]["held"].is_array(), "{curves} step {steps}: {r}");
            assert!(r["stopped_by_contact"].is_null() && r["moved"] == true, "{r}");
            assert!(now < hj, "{curves} step {steps}: J from {hj} to {now}: {r}");
            assert!(steps < 40, "{curves} step {steps}: {r}");
            (hj, framed) = (now, framed + 1);
        };
        counts::curves(true);
        println!("curves {curves}: {steps} steps, at most {most} checks in one");
        assert!(most <= 300 + 15, "{curves}: a step checked {most} positions");
        assert!(curves == (framed == 0), "{curves}: {framed} steps stopped short");
        let d = held(&last)[0]["distance"].as_f64().unwrap_or(f64::NAN);
        let (hj, hh) = (value(&mut s, "HJ"), value(&mut s, "HH"));
        assert!((hj + 20.0).abs() < 1e-6 && (hh - th_edge(hj, d)).abs() < 1e-5, "{curves}: J {hj}, H {hh}, by hand {}: {last}", th_edge(hj, d));
    }
}
