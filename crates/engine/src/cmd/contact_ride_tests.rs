//! `joint.reach` with `slide` on following a stored contact curve (P4, stage 2), on the two-arm
//! probes of the slide tests: each drag run twice, riding and as today's slide (curves off), the two
//! ending in the same places; and what a drag rides on as the design changes under it.

use cad_geom::det::DetMath;
use serde_json::Value;
use solidcraft_derive::json;
use solidcraft_kernel::api::record::Vec3;

use super::slide_tests::{A, B, Extra, RS, S0, clear, face_dist, probe, rot, sleeve, th_catch, th_edge, value};
use super::tests::{place, run};
use crate::Session;
use crate::cmd::motion::contact_curves::{Coord, Kind, free_values};
use crate::cmd::motion::contact_ride::{counts, entries, riding};
use crate::schema::joints::ContactStop;

/// Degrees a riding step may end from where today's slide ends.
const SAME_DEG: f64 = 1e-6;

/// `joint.reach` of J's sleeve centre to where J at `tj`° has it (mirrored in y with `mirror`), with
/// sliding on, and curves on or off.
fn step(s: &mut Session, curves: bool, tj: f64, mirror: bool) -> Value {
    counts::curves(curves);
    let at = place(s, "J", Vec3::new(S0.0, S0.1, 2.0));
    let to = sleeve(tj);
    let y = if mirror { -to.1 } else { to.1 };
    let r = run(s, "joint.reach", json!({"occurrence": "J", "at": [at.x, at.y, at.z], "point": [to.0, y, 2.0], "slide": true}));
    counts::curves(true);
    r
}

/// Degrees a step that ends at a second touch may end from today's: a drive comes to rest anywhere
/// from 1.5 to 2 touch bands off the part it meets, a ride at 2.
const SECOND_DEG: f64 = 1e-4;

/// The two sessions' joints within [`SAME_DEG`].
fn same(on: &mut Session, off: &mut Session, joints: &[&str], what: &str) {
    within(on, off, joints, [SAME_DEG; 2], what);
}

fn within(on: &mut Session, off: &mut Session, joints: &[&str], tol: [f64; 2], what: &str) {
    for (k, j) in joints.iter().enumerate() {
        let (a, b) = (value(on, j), value(off, j));
        assert!((a - b).abs() < tol[k.min(1)], "{what}: {j} riding {a}, sliding {b}");
    }
}

fn followed(r: &Value) -> bool {
    r["slid"]["followed_curve"] == true
}

fn held(r: &Value) -> &Vec<Value> {
    r["slid"]["held"].as_array().unwrap_or_else(|| panic!("no touch held: {r}"))
}

fn coord(s: &Session, joint: &str) -> Coord {
    (s.doc.assembly.joints.iter().find(|j| j.name == joint).unwrap_or_else(|| panic!("no joint {joint}")).id, 0)
}

/// Runs `tjs` riding and as today's slide on two copies of a probe: the same places step by step (J's
/// and H's hinges within `tol` degrees, else [`SAME_DEG`]), the same `reached`, and whether it stopped
/// on a contact; the replies of the steps.
fn both(make: impl Fn() -> Session, tjs: &[f64], tol: &[[f64; 2]], mirror: bool) -> (Session, Vec<Value>, Vec<Value>) {
    let (mut on, mut off) = (make(), make());
    let (mut ons, mut offs) = (Vec::new(), Vec::new());
    for (k, &tj) in tjs.iter().enumerate() {
        let a = step(&mut off, false, tj, mirror);
        let b = step(&mut on, true, tj, mirror);
        within(&mut on, &mut off, &["HJ", "HH"], tol.get(k).copied().unwrap_or([SAME_DEG; 2]), &format!("{tj}: {b}\n{a}"));
        assert_eq!(a["reached"], b["reached"], "{tj}: {b}\n{a}");
        assert_eq!(a["stopped_by_contact"].is_object(), b["stopped_by_contact"].is_object(), "{tj}: {b}\n{a}");
        assert!(a.get("slid").is_none_or(|s| s.get("followed_curve").is_none()), "{a}");
        clear(&mut on);
        ons.push(b);
        offs.push(a);
    }
    (on, ons, offs)
}

#[test]
fn riding_the_edge_ends_where_sliding_does_and_drives_nothing() {
    let (mut on, mut off) = (probe(Extra::None), probe(Extra::None));
    counts::take();
    for (k, tj) in [-4.0, -8.0, -12.0, -16.0, -20.0].into_iter().enumerate() {
        let a = step(&mut off, false, tj, false);
        let (slid, _) = counts::take();
        assert!(slid > 0, "today's slide drives");
        let b = step(&mut on, true, tj, false);
        let (drives, (rides, placements)) = counts::take();
        assert!(followed(&b), "{tj}: {b}");
        assert_eq!(rides, 1, "{b}");
        // The first step drives to the touch and joins the curve there; the rest only ride it.
        if k > 0 {
            assert_eq!(drives, 0, "{tj}: {b}");
        }
        assert!(placements > 0 && riding(&on), "{tj}");
        assert_eq!((a["reached"].clone(), b["reached"].clone()), (Value::Bool(true), Value::Bool(true)), "{b}");
        same(&mut on, &mut off, &["HJ", "HH"], &format!("{tj}: {b}\n{a}"));
        // The same touch held, at the same distance.
        let (ha, hb) = (held(&a), held(&b));
        assert_eq!((hb.len(), hb[0]["on"].clone(), hb[0]["by"].clone()), (1, ha[0]["on"].clone(), ha[0]["by"].clone()), "{b}");
        let (da, db) = (ha[0]["distance"].as_f64().unwrap_or(f64::NAN), hb[0]["distance"].as_f64().unwrap_or(f64::NAN));
        assert!((da - db).abs() < 1e-9, "{da} {db}");
        // And where the held distance has H, by hand.
        let (hj, hh) = (value(&mut on, "HJ"), value(&mut on, "HH"));
        assert!((hh - th_edge(hj, db)).abs() < 1e-5, "{tj}: H at {hh}, by hand {}", th_edge(hj, db));
        clear(&mut on);
    }
}

#[test]
fn riding_goes_on_past_where_a_round_runs_into_an_edge_in_one_step() {
    // Mirrored, from on the catch: today's slide stops where the catch runs into the edge and goes on
    // along the edge from the next step; riding goes on onto the edge in the same step.
    let start = || {
        let mut s = probe(Extra::Mirror);
        let th = th_catch(22.0, RS + super::slide_tests::RC + super::slide_tests::G, -24.6);
        run(&mut s, "contact.enable_sets", json!({"enabled": false}));
        run(&mut s, "joint.drive", json!({"joint": "HJ", "value": -22.0}));
        run(&mut s, "joint.drive", json!({"joint": "HH", "value": -th}));
        run(&mut s, "contact.enable_sets", json!({"enabled": true}));
        s
    };
    let (mut on, mut off) = (start(), start());
    let mut th = -value(&mut on, "HH");
    let mut onto_edge = 0;
    for tj in [21.0, 19.0, 17.0, 15.0, 13.0, 11.0] {
        let b = step(&mut on, true, tj, true);
        let a = step(&mut off, false, tj, true);
        clear(&mut on);
        assert!(followed(&b), "{tj}: {b}");
        assert_eq!(b["reached"], true, "{tj}: {b}");
        let h = held(&b);
        let last = &h[h.len() - 1];
        let (on_, d) = (last["on"].as_str().unwrap_or_default(), last["distance"].as_f64().unwrap_or(f64::NAN));
        let (hj, hh) = (-value(&mut on, "HJ"), -value(&mut on, "HH"));
        assert!((hj - tj).abs() < 1e-6, "{hj}");
        let hand = if on_ == "arc" { th_catch(hj, d, th) } else { th_edge(hj, d) };
        assert!((hh - hand).abs() < 1e-5, "{tj}: H at {hh}, by hand {hand}: {b}");
        th = hh;
        if h.len() == 2 {
            // Across the seam: the catch, then the edge.
            assert_eq!((h[0]["on"].as_str(), h[1]["on"].as_str()), (Some("arc"), Some("edge")), "{b}");
            onto_edge += 1;
        }
        // Where today's slide reached the target too, the same place.
        if a["reached"] == true {
            same(&mut on, &mut off, &["HJ", "HH"], &format!("{tj}: {b}\n{a}"));
        }
    }
    assert_eq!(onto_edge, 1);
}

/// How far J's bump (r 1 at (43, 4.5) as built) stands off H's edge plane, centre to plane, J at `tj`°
/// and H at `th`°.
fn bump_dist(tj: f64, th: f64) -> f64 {
    let n = (-th.to_radians().det_cos(), -th.to_radians().det_sin());
    let (c, p) = (rot((43.0, 4.5), A, tj), rot((super::slide_tests::FACE_X, 0.0), B, th));
    (c.0 - p.0) * n.0 + (c.1 - p.1) * n.1
}

#[test]
fn a_ride_goes_on_over_a_corner_the_reach_pulls_it_on_over() {
    // The bump on J's sleeve meets H's edge: the curve's corner. J's point moves with J's hinge alone,
    // so the further J turns the nearer it gets: on along the bump's piece, the bump pushing H. Today's
    // slide stops at the bump, holding one touch of a pair (see the slide tests' second touch of the
    // parts held): riding goes on, to where the bump holds H by hand.
    let mut s = probe(Extra::Bump);
    let r = step(&mut s, true, -20.0, false);
    clear(&mut s);
    assert!(followed(&r) && r["reached"] == true, "{r}");
    let h = held(&r);
    assert_eq!(h.len(), 2, "{r}");
    let d = h[1]["distance"].as_f64().unwrap_or(f64::NAN);
    assert!(d > 1.0 && d < 1.0 + 1e-3, "{r}");
    let (hj, hh) = (value(&mut s, "HJ"), value(&mut s, "HH"));
    assert!((hj + 20.0).abs() < 1e-6, "{hj}");
    let hand = super::slide_tests::bisect(|th| bump_dist(hj, th) - d, -60.0, 60.0);
    assert!((hh - hand).abs() < 1e-5, "H at {hh}, by hand {hand}");
    // The sleeve is off H's edge now.
    assert!(face_dist(hj, hh) - RS > 1e-3);
}

/// The probe with a post on J (r 1, at (54.8, -6), on an arm under H) to the right of H's catch: as J
/// pushes H round by its edge, the catch turns into the post. The sleeve on the edge and the post on
/// the catch press H opposite ways: a corner of J's and H's curve where nothing is left free.
fn jammed() -> Session {
    let mut s = probe(Extra::None);
    let mut r = |cmd: &str, p: Value| {
        run(&mut s, cmd, p);
    };
    r("component.activate", json!({"component": "J"}));
    r("solid.cylinder", json!({"radius": 1.5, "height": 6, "base": [42, -12, -5], "axis": [0, 0, 1], "operation": "join", "targets": ["JawB"]}));
    r("solid.box", json!({"length": 16, "width": 8.5, "height": 3, "corner": [40.5, -13.5, -5], "operation": "join", "targets": ["JawB"]}));
    r("solid.cylinder", json!({"radius": 1, "height": 9, "base": [54.8, -6, -5], "axis": [0, 0, 1], "operation": "join", "targets": ["JawB"]}));
    r("component.activate", json!({"component": 0}));
    s
}

#[test]
fn a_ride_at_a_corner_it_presses_into_both_sides_of_stops_there() {
    // The curve's trace (stage 1) does not get past this corner: it ends there, lost. A ride up to it
    // gives the step to today's slide, which stops where the post meets the catch; nothing passes into
    // anything, and the steps after it stay there.
    let (mut on, ons, offs) = both(jammed, &[-2.0, -12.0], &[[SAME_DEG; 2], [SECOND_DEG; 2]], false);
    assert!(followed(&ons[0]), "{}", ons[0]);
    let r = &ons[1];
    assert!(!followed(r) && r["reached"] == false, "{r}");
    assert!(r["stopped_by_contact"].is_object() && offs[1]["stopped_by_contact"].is_object(), "{r}");
    clear(&mut on);
    // Still on H's edge, and the next steps stay there.
    let hj = value(&mut on, "HJ");
    assert!(hj < -1.0 && hj > -12.0, "{hj}");
    let gap = face_dist(hj, value(&mut on, "HH")) - RS;
    assert!(gap > 0.0 && gap < 1e-3, "{gap}");
    for _ in 0..2 {
        step(&mut on, true, -12.0, false);
        clear(&mut on);
        assert!((value(&mut on, "HJ") - hj).abs() < 1e-6);
    }
}

#[test]
fn a_ride_goes_on_round_the_catch_where_the_edge_ends() {
    // Twin of the slide test that stops where the edge ends: the edge runs on into the catch smoothly,
    // and a ride goes on round the catch.
    let mut s = probe(Extra::None);
    let r = step(&mut s, true, -35.0, false);
    clear(&mut s);
    assert!(followed(&r), "{r}");
    let h = held(&r);
    let last = &h[h.len() - 1];
    assert_eq!((h[0]["on"].as_str(), last["on"].as_str()), (Some("edge"), Some("arc")), "{r}");
    let d = last["distance"].as_f64().unwrap_or(f64::NAN);
    let (hj, hh) = (value(&mut s, "HJ"), value(&mut s, "HH"));
    // The sleeve's centre `d` from the catch's, by hand (H's branch near where it is).
    let off = |th: f64| {
        let (a, b) = (sleeve(hj), rot(super::slide_tests::K0, B, th));
        (a.0 - b.0).det_hypot(a.1 - b.1) - d
    };
    let hand = super::slide_tests::bisect(off, hh - 1.0, hh + 1.0);
    assert!(off(hh - 1.0) * off(hh + 1.0) < 0.0 && (hh - hand).abs() < 1e-5, "H at {hh}, by hand {hand}: {r}");
}

#[test]
fn a_ride_from_a_hair_either_side_of_a_seam_goes_on_along_the_edge() {
    // Twin of the slide test from either side of where the catch runs into the edge: the state names a
    // piece either side of the knot, and the step goes on along the edge.
    for tj0 in [22.0, 21.0] {
        let mut s = probe(Extra::Mirror);
        let th = th_catch(tj0, RS + super::slide_tests::RC + super::slide_tests::G, -24.6);
        run(&mut s, "contact.enable_sets", json!({"enabled": false}));
        run(&mut s, "joint.drive", json!({"joint": "HJ", "value": -tj0}));
        run(&mut s, "joint.drive", json!({"joint": "HH", "value": -th}));
        run(&mut s, "contact.enable_sets", json!({"enabled": true}));
        let mut tj = tj0;
        let mut ended_on_edge = false;
        while tj > 9.0 {
            tj -= 2.0;
            let r = step(&mut s, true, tj, true);
            clear(&mut s);
            assert!(followed(&r) && r["reached"] == true, "{tj}: {r}");
            let h = held(&r);
            ended_on_edge = h[h.len() - 1]["on"].as_str() == Some("edge");
        }
        assert!(ended_on_edge);
    }
}

#[test]
fn a_second_touch_of_a_pair_one_value_moves_stops_a_ride_where_it_stops_a_slide() {
    let (mut on, ons, offs) = both(|| probe(Extra::Stop), &[-4.0, -20.0], &[[SECOND_DEG; 2]; 2], false);
    assert!(ons.iter().all(followed), "{ons:?}");
    let names = |r: &Value| {
        let mut n: Vec<String> =
            r["slid"]["nothing_left_free"].as_array().map(|n| n.iter().filter_map(Value::as_str).map(str::to_string).collect()).unwrap_or_default();
        n.sort();
        n
    };
    assert_eq!(names(&ons[1]), names(&offs[1]), "{}\n{}", ons[1], offs[1]);
    assert_eq!(ons[1]["reached"], false);
    // H against the pin, the sleeve still on H's edge.
    let gap = face_dist(value(&mut on, "HJ"), value(&mut on, "HH")) - RS;
    assert!(gap > 0.0 && gap < 1e-3, "{gap}");
    // The next step stays there.
    let hj = value(&mut on, "HJ");
    step(&mut on, true, -20.0, false);
    clear(&mut on);
    assert!((value(&mut on, "HJ") - hj).abs() < 1e-6);
}

#[test]
fn a_ride_stops_at_a_joint_limit_where_a_slide_does() {
    let limited = || {
        let mut s = probe(Extra::None);
        run(&mut s, "joint.limits", json!({"joint": "HH", "min": -30, "max": 10}));
        s
    };
    // Today's slide stops at the limit to about 1e-5 degree; the ride on the curve at it.
    let (mut on, ons, _) = both(limited, &[-4.0, -8.0, -12.0, -16.0], &[[SAME_DEG; 2], [SECOND_DEG; 2], [SECOND_DEG; 2], [SECOND_DEG; 2]], false);
    assert!(ons.iter().all(followed), "{ons:?}");
    assert!((value(&mut on, "HH") - 10.0).abs() < 1e-9);
    // Where the held distance has H at the limit, by hand.
    let d = held(&ons[3])[0]["distance"].as_f64().unwrap_or(f64::NAN);
    let hand = super::slide_tests::bisect(|tj| th_edge(tj, d) - 10.0, -4.0, -12.0);
    let hj = value(&mut on, "HJ");
    assert!((hj - hand).abs() < 1e-6, "{hj} by hand {hand}");
}

#[test]
fn a_ride_round_a_pocket_stops_at_the_fold_where_a_slide_does() {
    // At the fold H's hinge turns without bound for J's: J's within a millionth of a degree is H's
    // within a thousandth.
    let fold = [SAME_DEG, 1e-3];
    let (_, ons, offs) = both(|| probe(Extra::Cup), &[-2.0, -3.5, -5.0, -8.0], &[[SAME_DEG; 2], [SAME_DEG; 2], [SAME_DEG; 2], fold], false);
    assert!(ons.iter().all(followed), "{ons:?}");
    for r in [&ons[3], &offs[3]] {
        assert!(r["slid"]["stopped_by_held_loop"].is_array() && r["stopped_by_contact"].is_object(), "{r}");
    }
}

#[test]
fn a_drag_leaves_the_curve_away_from_the_touch_and_joins_it_again() {
    let (mut on, mut off) = (probe(Extra::None), probe(Extra::None));
    for tj in [-4.0, -8.0] {
        step(&mut off, false, tj, false);
        assert!(followed(&step(&mut on, true, tj, false)));
    }
    // Back the way it came, away from H: plain reaches, nothing held.
    for tj in [-6.0, 3.0] {
        let a = step(&mut off, false, tj, false);
        let b = step(&mut on, true, tj, false);
        assert!(b.get("slid").is_none() && a.get("slid").is_none(), "{b}\n{a}");
        assert!(!riding(&on), "{tj}");
        same(&mut on, &mut off, &["HJ", "HH"], &format!("{tj}: {b}"));
        clear(&mut on);
    }
    for tj in [-10.0, -14.0] {
        let a = step(&mut off, false, tj, false);
        let b = step(&mut on, true, tj, false);
        assert!(followed(&b), "{b}");
        same(&mut on, &mut off, &["HJ", "HH"], &format!("{tj}: {b}\n{a}"));
        clear(&mut on);
    }
}

/// The probe with J's hinge on a carrier hinged to the base: three values move J against H, which no
/// curve of two covers.
fn carried() -> Session {
    let mut s = probe(Extra::None);
    let mut r = |cmd: &str, p: Value| {
        run(&mut s, cmd, p);
    };
    r("component.create", json!({"name": "K"}));
    r("solid.box", json!({"length": 8, "width": 30, "height": 2, "corner": [36, -70, -5], "operation": "new", "body_name": "KB"}));
    r("component.activate", json!({"component": 0}));
    r("joint.delete", json!({"joint": "HJ"}));
    r(
        "joint.as_built",
        json!({"type": "revolute", "a": "Base", "b": "K", "at": {"occurrence": "Base", "point": [40, -66, 0], "z": [0, 0, 1]}, "name": "HK"}),
    );
    r(
        "joint.as_built",
        json!({"type": "revolute", "a": "K", "b": "J", "at": {"occurrence": "K", "point": [A.0, A.1, 0], "z": [0, 0, 1]}, "name": "HJ"}),
    );
    s
}

#[test]
fn a_touch_no_curve_covers_is_slid_as_today_to_the_byte() {
    let (mut on, mut off) = (carried(), carried());
    for tj in [-4.0, -8.0, -12.0] {
        let a = step(&mut off, false, tj, false);
        let b = step(&mut on, true, tj, false);
        assert_eq!(serde_json::to_string(&b).ok(), serde_json::to_string(&a).ok(), "{tj}");
        assert!(!riding(&on));
    }
    assert!(held(&step(&mut on, true, -14.0, false)).len() == 1);
}

#[test]
fn with_sliding_off_or_away_from_contact_nothing_rides() {
    let (mut a, mut b) = (probe(Extra::None), probe(Extra::None));
    for tj in [-4.0, -8.0] {
        let at = place(&a, "J", Vec3::new(S0.0, S0.1, 2.0));
        let to = sleeve(tj);
        let p = json!({"occurrence": "J", "at": [at.x, at.y, at.z], "point": [to.0, to.1, 2.0]});
        counts::curves(false);
        let ra = run(&mut a, "joint.reach", p.clone());
        counts::curves(true);
        let rb = run(&mut b, "joint.reach", p);
        assert_eq!(serde_json::to_string(&ra).ok(), serde_json::to_string(&rb).ok());
        assert!(rb.get("slid").is_none() && !riding(&b));
    }
    // A step with sliding off after riding drops what it rode on.
    let mut s = probe(Extra::None);
    assert!(followed(&step(&mut s, true, -4.0, false)) && riding(&s));
    let at = place(&s, "J", Vec3::new(S0.0, S0.1, 2.0));
    let to = sleeve(-8.0);
    run(&mut s, "joint.reach", json!({"occurrence": "J", "at": [at.x, at.y, at.z], "point": [to.0, to.1, 2.0]}));
    assert!(!riding(&s));
}

#[test]
fn edits_drop_what_a_drag_rides_on_and_values_and_limits_set_elsewhere_do_not_corrupt_it() {
    // A joint's offset: another design. Its curve is kept beside the first.
    let (mut on, mut off) = (probe(Extra::None), probe(Extra::None));
    for tj in [-4.0, -8.0] {
        step(&mut off, false, tj, false);
        step(&mut on, true, tj, false);
    }
    let first = entries(&on);
    for s in [&mut on, &mut off] {
        run(s, "joint.edit", json!({"joint": "HJ", "offset": 1}));
    }
    for tj in [-12.0, -14.0] {
        let a = step(&mut off, false, tj, false);
        let b = step(&mut on, true, tj, false);
        assert!(followed(&b), "{b}");
        same(&mut on, &mut off, &["HJ", "HH"], &format!("{tj}: {b}\n{a}"));
        clear(&mut on);
    }
    let two = entries(&on);
    let mut prints: Vec<u64> = two.clone();
    prints.sort_unstable();
    prints.dedup();
    assert!(prints.len() == 2 && first.iter().all(|f| two.contains(f)), "{first:?} {two:?}");
    // Back to the first design: its entries kept, and nothing of any other design. (Its curve is found
    // again where the drag is on what was built of it; this far along it, a curve is started anew.)
    for s in [&mut on, &mut off] {
        run(s, "joint.edit", json!({"joint": "HJ", "offset": 0}));
    }
    let b = step(&mut on, true, -15.0, false);
    let a = step(&mut off, false, -15.0, false);
    assert!(followed(&b), "{b}");
    same(&mut on, &mut off, &["HJ", "HH"], &format!("{b}\n{a}"));
    let after = entries(&on);
    assert!(after.len() <= two.len() + 1 && after.iter().all(|f| prints.contains(f)) && first.iter().all(|f| after.contains(f)), "{two:?} {after:?}");

    // The contact set suppressed: nothing to ride, nothing touches.
    for s in [&mut on, &mut off] {
        run(s, "contact.edit", json!({"set": "JH", "suppressed": true}));
    }
    let b = step(&mut on, true, -17.0, false);
    assert!(b.get("slid").is_none() && !riding(&on), "{b}");
    for s in [&mut on, &mut off] {
        run(s, "contact.edit", json!({"set": "JH", "suppressed": false}));
        run(s, "joint.drive", json!({"joint": "HJ", "value": -16.0}));
    }

    // A value another command set: dropped, joined again where the next stop is.
    let (mut on, mut off) = (probe(Extra::None), probe(Extra::None));
    for tj in [-4.0, -8.0] {
        step(&mut off, false, tj, false);
        step(&mut on, true, tj, false);
    }
    for s in [&mut on, &mut off] {
        let hh = value(s, "HH");
        run(s, "joint.drive", json!({"joint": "HH", "value": hh + 2.0}));
    }
    for tj in [-12.0, -14.0] {
        let a = step(&mut off, false, tj, false);
        let b = step(&mut on, true, tj, false);
        assert!(followed(&b), "{b}");
        same(&mut on, &mut off, &["HJ", "HH"], &format!("{tj}: {b}\n{a}"));
    }
    // A limit another command set: still riding, and held to it.
    for s in [&mut on, &mut off] {
        run(s, "joint.limits", json!({"joint": "HJ", "min": -16, "max": 30}));
    }
    counts::take();
    let b = step(&mut on, true, -20.0, false);
    assert_eq!(counts::take().0, 0, "{b}");
    let a = step(&mut off, false, -20.0, false);
    assert!(followed(&b), "{b}");
    same(&mut on, &mut off, &["HJ", "HH"], &format!("{b}\n{a}"));
    assert!((value(&mut on, "HJ") + 16.0).abs() < 1e-6);
    clear(&mut on);
}

/// The second arm's hinge, and the pin it can come to (grounded, r 2, a set of its own with it).
const A2: (f64, f64) = (20.0, -40.0);
const PIN2: (f64, f64) = (30.0, -10.0);

/// The probe with a second arm J2 (x 16..24, hinged at [`A2`]) tied to J by a coupler C over both
/// (pinned to J at (40, -20) and to J2 at (20, -20)): a closed loop that turns J2 as J turns. J2's
/// hinge is a value of the design that does not move freely.
fn looped() -> Session {
    let mut s = probe(Extra::None);
    let mut r = |cmd: &str, p: Value| {
        run(&mut s, cmd, p);
    };
    r("component.create", json!({"name": "J2"}));
    r("solid.box", json!({"length": 8, "width": 40, "height": 4, "corner": [16, -40, 0], "operation": "new", "body_name": "Arm2B"}));
    r("component.activate", json!({"component": 0}));
    r("component.create", json!({"name": "C"}));
    r("solid.box", json!({"length": 24, "width": 4, "height": 4, "corner": [18, -22, 4], "operation": "new", "body_name": "CB"}));
    r("component.activate", json!({"component": 0}));
    r("component.create", json!({"name": "Pin"}));
    r("solid.cylinder", json!({"radius": 2, "height": 4, "base": [PIN2.0, PIN2.1, 0], "axis": [0, 0, 1], "operation": "new", "body_name": "PinB"}));
    r("component.activate", json!({"component": 0}));
    r("occurrence.ground", json!({"occurrence": "Pin:1", "grounded": true}));
    let pin = |a: &str, b: &str, (x, y): (f64, f64), name: &str| json!({"type": "revolute", "a": a, "b": b, "at": {"occurrence": a, "point": [x, y, 0], "z": [0, 0, 1]}, "name": name});
    r("joint.as_built", pin("Base", "J2", A2, "HJ2"));
    r("joint.as_built", pin("J", "C", (40.0, -20.0), "JC"));
    r("joint.as_built", pin("C", "J2", (20.0, -20.0), "CJ2"));
    r("contact.create", json!({"occurrences": ["J2", "Pin"], "name": "JP"}));
    r("contact.enable_sets", json!({"enabled": true}));
    s
}

/// J's angle (as J2's, the loop a parallelogram) where J2's arm's right face is `d` from the pin's
/// round.
fn j2_meets_pin(d: f64) -> f64 {
    let f = |tj: f64| {
        // The pin's centre in J2's own frame: J2's face is x 24.
        let p = rot(PIN2, A2, -tj);
        p.0 - 24.0 - 2.0 - d
    };
    super::slide_tests::bisect(f, 0.0, -20.0)
}

#[test]
fn values_a_loop_ties_are_left_out_and_the_ride_stops_where_the_tied_arm_meets_its_pin() {
    let s = looped();
    // Of J's and J2's hinges and the coupler's pins only one moves freely: the first, J's.
    let free = free_values(&s).unwrap_or_else(|| panic!("no free values"));
    assert_eq!(free, vec![coord(&s, "HJ"), coord(&s, "HH")]);
    let curves = s.contact_curves.clone();
    let mut kept = curves.lock().unwrap_or_else(|e| e.into_inner());
    let stop = |a: &str, b: &str| ContactStop { a: format!("{a}:1"), b: format!("{b}:1"), fraction: 1.0 };
    // J and H: a curve in J's and H's hinges, the hand curve.
    let i = kept.find_or_start(&s, &stop("J", "H"), &free).unwrap_or_else(|e| panic!("{e:?}"));
    let Kind::Curve(c) = &kept.entries()[i].kind else { panic!("not a curve") };
    assert_eq!(c.coords, [coord(&s, "HJ"), coord(&s, "HH")]);
    let d = c.target;
    let (lo, hi) = c.span();
    for n in (lo..=hi).filter_map(|i| c.node(i)) {
        let (tj, th) = (n.at[0].to_degrees(), n.at[1].to_degrees());
        assert!((face_dist(tj, th) - RS - d).abs() < 1e-8, "{tj} {th}");
    }
    // J2 and its pin: moved through the loop by J's hinge alone, not never.
    let j = kept.find_or_start(&s, &stop("J2", "Pin"), &free).unwrap_or_else(|e| panic!("{e:?}"));
    match &kept.entries()[j].kind {
        Kind::Stops(st) => assert_eq!(st.coord, coord(&s, "HJ")),
        _ => panic!("J2 and the pin are moved by J's hinge"),
    }
    drop(kept);
    // A drag riding J on H's edge stops where J2 meets its pin, as today's slide does.
    let (mut on, ons, offs) = both(looped, &[-4.0, -12.0], &[[SAME_DEG; 2], [SECOND_DEG; 2]], false);
    assert!(ons.iter().all(followed), "{ons:?}");
    assert_eq!(ons[1]["reached"], false, "{}", ons[1]);
    assert!(ons[1]["stopped_by_contact"].is_object() && offs[1]["stopped_by_contact"].is_object());
    let hj = value(&mut on, "HJ");
    assert!((hj - j2_meets_pin(0.0)).abs() < 1e-3, "{hj} by hand {}", j2_meets_pin(0.0));
    assert!((value(&mut on, "HJ2") - hj).abs() < 1e-6);
    clear(&mut on);
    // And on to where it can't go: no further, nothing passing into anything.
    step(&mut on, true, -14.0, false);
    clear(&mut on);
    assert!(value(&mut on, "HJ") >= hj - 1e-6);
}

/// The elbow probe: an arm U hinged to the base at the origin (x -4..34, z 0..4), a forearm F hinged
/// on U at (30, 0) (x 30..55, z 4..8) with a round tip r 3 at (55, 0), and a grounded wall whose face
/// is y 30 (z 4..8), F and the wall a contact set. The tip's centre is moved by both hinges. With
/// `finger`, a finger L hinged on F at the tip (x 55..67, z 8..12): a third value that moves its end.
fn elbow(finger: bool) -> Session {
    elbow_with(finger, None)
}

/// The elbow probe ([`elbow`]), with `post` a grounded post whose face is x `post` (y 20..29.5, z
/// 4..8, right of it), F and the post a contact set made before F and the wall's.
fn elbow_with(finger: bool, post: Option<f64>) -> Session {
    let mut s = Session::default();
    let mut r = |cmd: &str, p: Value| {
        run(&mut s, cmd, p);
    };
    let body = |name: &str, corner: [f64; 3], size: [f64; 3], body: &str| {
        (name.to_string(), json!({"length": size[0], "width": size[1], "height": size[2], "corner": corner, "operation": "new", "body_name": body}))
    };
    let mut parts = vec![
        body("Base", [-20.0, -40.0, -10.0], [100.0, 80.0, 4.0], "BaseB"),
        body("U", [-4.0, -3.0, 0.0], [38.0, 6.0, 4.0], "UB"),
        body("F", [30.0, -2.0, 4.0], [25.0, 4.0, 4.0], "FB"),
        body("Wall", [-20.0, 30.0, 4.0], [100.0, 10.0, 4.0], "WallB"),
    ];
    if finger {
        parts.push(body("L", [55.0, -1.5, 8.0], [12.0, 3.0, 4.0], "LB"));
    }
    if let Some(x) = post {
        parts.push(body("Post", [x, 20.0, 4.0], [10.0, 9.5, 4.0], "PostB"));
    }
    for (name, p) in parts {
        r("component.create", json!({"name": name}));
        r("solid.box", p);
        if name == "F" {
            r("solid.cylinder", json!({"radius": 3, "height": 4, "base": [55, 0, 4], "axis": [0, 0, 1], "operation": "join", "targets": ["FB"]}));
        }
        r("component.activate", json!({"component": 0}));
    }
    r("occurrence.ground", json!({"occurrence": "Base:1", "grounded": true}));
    r("occurrence.ground", json!({"occurrence": "Wall:1", "grounded": true}));
    let hinge = |a: &str, b: &str, x: f64, name: &str| json!({"type": "revolute", "a": a, "b": b, "at": {"occurrence": a, "point": [x, 0, 0], "z": [0, 0, 1]}, "name": name});
    r("joint.as_built", hinge("Base", "U", 0.0, "HU"));
    r("joint.as_built", hinge("U", "F", 30.0, "HF"));
    if finger {
        r("joint.as_built", hinge("F", "L", 55.0, "HL"));
    }
    if post.is_some() {
        r("occurrence.ground", json!({"occurrence": "Post:1", "grounded": true}));
        r("contact.create", json!({"occurrences": ["F", "Post"], "name": "FP"}));
    }
    r("contact.create", json!({"occurrences": ["F", "Wall"], "name": "FW"}));
    r("contact.enable_sets", json!({"enabled": true}));
    s
}

/// The elbow probe's tip centre (F's (55, 0, 6) as built).
const TIP: (f64, f64, f64) = (55.0, 0.0, 6.0);

/// `joint.reach` of `occ`'s point `local` (as built) to (x, y) at the point's own height, with sliding
/// on, and curves on or off.
fn pull(s: &mut Session, curves: bool, occ: &str, local: (f64, f64, f64), (x, y): (f64, f64)) -> Value {
    counts::curves(curves);
    let at = place(s, occ, Vec3::new(local.0, local.1, local.2));
    let r = run(s, "joint.reach", json!({"occurrence": occ, "at": [at.x, at.y, at.z], "point": [x, y, at.z], "slide": true}));
    counts::curves(true);
    r
}

/// How far the elbow probe's tip centre is from (x, y) in its plane.
fn tip_miss(s: &Session, (x, y): (f64, f64)) -> f64 {
    let p = place(s, "F", Vec3::new(TIP.0, TIP.1, TIP.2));
    (p.x - x).det_hypot(p.y - y)
}

#[test]
fn a_ride_where_both_values_move_the_point_ends_nearest_the_target_along_the_touch() {
    // Targets above the wall: the nearest place the tip can be is straight below each, its centre the held
    // distance off the wall's face (the arm stays bent as the first reach bends it, its elbow up: from
    // tip x 35.75 on, the forearm's edge by the elbow comes to the wall as well). Some steps go far along
    // the wall in one step.
    let (mut on, mut off) = (elbow(false), elbow(false));
    for to in [(45.0, 45.0), (43.0, 45.0), (38.0, 45.0), (41.0, 50.0), (37.0, 42.0), (44.5, 60.0)] {
        let a = pull(&mut off, false, "F", TIP, to);
        let b = pull(&mut on, true, "F", TIP, to);
        assert!(followed(&b), "{to:?}: {b}");
        assert_eq!(b["reached"], false, "{b}");
        let d = held(&b)[0]["distance"].as_f64().unwrap_or(f64::NAN);
        let p = place(&on, "F", Vec3::new(TIP.0, TIP.1, TIP.2));
        assert!((p.y - (30.0 - d)).abs() < 1e-6, "{to:?}: tip at {p:?}, held {d}");
        let (miss, best) = (tip_miss(&on, to), to.1 - (30.0 - d));
        assert!(miss < best + 1e-6, "{to:?}: {miss} from the target, {best} the least: tip at {p:?}\n{b}");
        // No farther than today's slide.
        let today = tip_miss(&off, to);
        assert!(miss <= today + 1e-6, "{to:?}: riding {miss}, sliding {today}\n{b}\n{a}");
        // Short of the target, the touch held is what stopped it, as today's slide says; nothing else.
        let (stop, last) = (&b["stopped_by_contact"], &held(&b)[held(&b).len() - 1]);
        assert!(stop.is_object() && a["stopped_by_contact"].is_object(), "{to:?}: {b}\n{a}");
        assert_eq!((&stop["a"], &stop["b"], stop["fraction"].as_f64()), (&last["a"], &last["b"], Some(1.0)), "{b}");
        let none = |v: &Value, k: &str| v.get(k).is_none_or(Value::is_null);
        assert!(["stopped_by_held_loop", "nothing_left_free", "stopped_by_feature_end"].iter().all(|k| none(&b["slid"], k)), "{b}");
        assert!(none(&b, "stopped_by_loop") && none(&b, "stopped_by_limit"), "{b}");
        clear(&mut on);
    }
    // Past where the forearm's edge meets the wall: the ride stops at that corner, with what stopped it, as
    // far as today's slide (to the touch bands: the ride rests 2 bands off the second side, a drive 1.5 to 2).
    let to = (30.0, 45.0);
    let a = pull(&mut off, false, "F", TIP, to);
    let b = pull(&mut on, true, "F", TIP, to);
    assert!(followed(&b) && b["reached"] == false, "{b}");
    assert!(b["stopped_by_contact"].is_object() || b["slid"]["nothing_left_free"].is_array(), "{b}");
    let (miss, today) = (tip_miss(&on, to), tip_miss(&off, to));
    let p = place(&on, "F", Vec3::new(TIP.0, TIP.1, TIP.2));
    assert!(miss <= today + 1e-5 && p.x > 35.0 && p.x < 36.5, "riding {miss} (tip at {p:?}), sliding {today}\n{b}\n{a}");
    clear(&mut on);
}

/// The elbow probe's hinges (degrees) with its tip centre at (x, y), the elbow down.
fn elbow_at((x, y): (f64, f64)) -> (f64, f64) {
    let (l1, l2) = (30.0, 25.0);
    let b = ((x * x + y * y - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)).det_acos();
    let a = y.det_atan2(x) - (l2 * b.det_sin()).det_atan2(l1 + l2 * b.det_cos());
    (a.to_degrees(), b.to_degrees())
}

#[test]
fn a_drag_that_joins_a_second_curve_of_a_pair_rides_on_that_one() {
    // Riding the wall near x 45, then set down far along it (contact sets off): the next stop starts
    // a second curve of the same pair, and the steps after ride on that one, as far as today's slide.
    let (mut on, mut off) = (elbow(false), elbow(false));
    pull(&mut off, false, "F", TIP, (45.0, 45.0));
    assert!(followed(&pull(&mut on, true, "F", TIP, (45.0, 45.0))));
    let (hu, hf) = elbow_at((20.0, 26.0));
    for s in [&mut on, &mut off] {
        run(s, "contact.enable_sets", json!({"enabled": false}));
        run(s, "joint.drive", json!({"joint": "HU", "value": hu}));
        run(s, "joint.drive", json!({"joint": "HF", "value": hf}));
        run(s, "contact.enable_sets", json!({"enabled": true}));
    }
    for (k, to) in [(18.0, 45.0), (16.0, 45.0), (14.0, 45.0)].into_iter().enumerate() {
        let a = pull(&mut off, false, "F", TIP, to);
        let b = pull(&mut on, true, "F", TIP, to);
        assert!(followed(&b), "{to:?}: {b}");
        let (miss, today) = (tip_miss(&on, to), tip_miss(&off, to));
        assert!(miss <= today + 1e-6, "{to:?}: riding {miss}, sliding {today}\n{b}\n{a}");
        if k == 0 {
            assert_eq!(entries(&on).len(), 2);
        }
        clear(&mut on);
    }
    assert_eq!(entries(&on).len(), 2);
}

#[test]
fn a_touch_one_value_moves_is_slid_as_today_and_nothing_is_built_for_it() {
    // H dragged by its catch into the pin right of its edge: only H's hinge moves the two.
    let (mut on, mut off) = (probe(Extra::Stop), probe(Extra::Stop));
    for dx in [2.0, 3.0, 4.0] {
        let drag = |s: &mut Session, curves: bool| {
            counts::curves(curves);
            let at = place(s, "H", Vec3::new(super::slide_tests::K0.0, super::slide_tests::K0.1, 2.0));
            let r = run(s, "joint.reach", json!({"occurrence": "H", "at": [at.x, at.y, at.z], "point": [at.x + dx, at.y, 2.0], "slide": true}));
            counts::curves(true);
            r
        };
        let (a, b) = (drag(&mut off, false), drag(&mut on, true));
        assert!(b["stopped_by_contact"].is_object(), "{b}");
        assert_eq!(serde_json::to_string(&b).ok(), serde_json::to_string(&a).ok(), "{dx}");
        assert!(!riding(&on));
    }
    // Declined for the pair, with nothing built for it: no stops scanned, no curve.
    let fp = crate::cmd::motion::contact_curves::fingerprint(&on);
    let kept = on.contact_curves.lock().unwrap_or_else(|e| e.into_inner());
    assert!(kept.declined(fp, ("Stop:1", "H:1"), None));
    assert!(kept.entries().iter().all(|e| matches!(e.kind, Kind::Never)), "{} entries", kept.entries().len());
}

#[test]
fn a_ride_that_needs_more_curve_than_a_reach_may_build_is_todays_slide_and_builds_on() {
    // A reach may build only a node or two: the first step needs more and is today's slide to the byte;
    // the next, from there, rides, no farther than today's.
    counts::budget(Some(1));
    let (mut on, mut off) = (elbow(false), elbow(false));
    let to = (45.0, 45.0);
    let (a, b) = (pull(&mut off, false, "F", TIP, to), pull(&mut on, true, "F", TIP, to));
    assert!(!followed(&b), "{b}");
    assert_eq!(serde_json::to_string(&b).ok(), serde_json::to_string(&a).ok());
    clear(&mut on);
    let (a, b) = (pull(&mut off, false, "F", TIP, to), pull(&mut on, true, "F", TIP, to));
    counts::budget(None);
    assert!(followed(&b) && b["stopped_by_contact"].is_object(), "{b}");
    let (miss, today) = (tip_miss(&on, to), tip_miss(&off, to));
    assert!(miss <= today + 1e-6, "riding {miss}, sliding {today}\n{b}\n{a}");
    clear(&mut on);
}

#[test]
fn a_ride_where_another_free_value_moves_the_point_too_is_todays_slide_to_the_byte() {
    let (mut on, mut off) = (elbow(true), elbow(true));
    for to in [(45.0, 60.0), (40.0, 60.0), (30.0, 58.0)] {
        let a = pull(&mut off, false, "L", (66.0, 0.0, 10.0), to);
        let b = pull(&mut on, true, "L", (66.0, 0.0, 10.0), to);
        assert!(b.get("slid").is_some(), "{to:?}: it slides: {b}");
        assert_eq!(serde_json::to_string(&b).ok(), serde_json::to_string(&a).ok(), "{to:?}");
        assert!(!riding(&on));
    }
    // Dragged by its tip, both values alone move the point: it rides.
    assert!(followed(&pull(&mut on, true, "F", TIP, (30.0, 45.0))));
}

#[test]
fn a_ride_checks_a_pair_it_moves_whatever_the_class_taken_where_it_joined_says() {
    // Every other pair classed as moved by nothing, as a class taken at a pose where nothing moves a
    // pair would have it. Each step ends where today's slide does, H against the pin, and no ride
    // takes a step to an end where H passes into it (one that left the pin out went on into it, and
    // only the check where it ended turned it back).
    counts::NEVER.with(|c| c.set(true));
    counts::take_passed();
    let (mut on, ons, offs) = both(|| probe(Extra::Stop), &[-4.0, -20.0], &[[SAME_DEG; 2], [SECOND_DEG; 2]], false);
    let passed = counts::take_passed();
    counts::NEVER.with(|c| c.set(false));
    assert_eq!(passed, 0, "a ride went into the pin: {}\n{}", ons[1], offs[1]);
    assert_eq!(ons[1]["reached"], false);
    let gap = face_dist(value(&mut on, "HJ"), value(&mut on, "HH")) - RS;
    assert!(gap > 0.0 && gap < 1e-3, "{gap}");
}

/// Every joint's values, as the design has them.
fn all_values(s: &Session) -> Vec<Vec<f64>> {
    s.doc.assembly.joints.iter().map(|j| j.values.clone()).collect()
}

#[test]
fn a_join_refused_where_a_drag_stays_stopped_is_worked_out_once_and_refused_again_the_same() {
    // The elbow probe's tip held against the wall, a post a hair right of it. Pulled up and right, the
    // drive stops where it stands, at rest on the wall, on the first pair it finds passing in: the tip
    // and the post, a hair apart, off the curve of the two. The same pull again works the join out once
    // more (the first built the curve), then no more: every step as the first, to the bit.
    let mut s = elbow_with(false, Some(43.05));
    let (hu, hf) = elbow_at((40.0, 26.8));
    run(&mut s, "contact.enable_sets", json!({"enabled": false}));
    run(&mut s, "joint.drive", json!({"joint": "HU", "value": hu}));
    run(&mut s, "joint.drive", json!({"joint": "HF", "value": hf}));
    run(&mut s, "contact.enable_sets", json!({"enabled": true}));
    let at = place(&s, "F", Vec3::new(TIP.0, TIP.1, TIP.2));
    let r = run(&mut s, "joint.reach", json!({"occurrence": "F", "at": [at.x, at.y, at.z], "point": [40.0, 45.0, at.z], "slide": false}));
    assert_eq!(r["stopped_by_contact"]["a"], "Wall:1", "{r}");
    counts::take_joins();
    let mut first: Option<(Option<String>, Vec<Vec<f64>>)> = None;
    for k in 0..6 {
        let r = pull(&mut s, true, "F", TIP, (50.0, 45.0));
        let joins = counts::take_joins();
        let stop = &r["stopped_by_contact"];
        assert_eq!((&stop["a"], stop["fraction"].as_f64(), &r["moved"]), (&json!("Post:1"), Some(0.0), &json!(false)), "{k}: {r}");
        assert!(!followed(&r) && !riding(&s), "{k}: {r}");
        let now = (serde_json::to_string(&r).ok(), all_values(&s));
        assert_eq!(&now, first.get_or_insert_with(|| now.clone()), "{k}");
        assert_eq!(joins, usize::from(k < 2), "{k}: {r}");
    }
    // A limit set on a hinge (which the fingerprint leaves out): worked out again once, the same.
    run(&mut s, "joint.limits", json!({"joint": "HU", "min": -170, "max": 170}));
    for k in 0..2 {
        pull(&mut s, true, "F", TIP, (50.0, 45.0));
        assert_eq!(counts::take_joins(), usize::from(k < 1), "{k}");
        assert_eq!(Some(&all_values(&s)), first.as_ref().map(|f| &f.1), "{k}");
    }
}

/// A two-bar arm and a block: an arm A1 on a hinge at the origin (x -6..56, z 0..5), an arm A2 on a
/// hinge on A1 at (50, 0) (x 44..96, y -5..5, z 5.5..10.5, rounds r 5 at both ends), and a grounded
/// block whose face y 45 runs right from its corner (40, 45), A2 and the block a contact set. Bent as
/// built at 30 and -60 degrees.
fn arm_and_block() -> Session {
    let mut s = Session::default();
    let mut r = |cmd: &str, p: Value| {
        run(&mut s, cmd, p);
    };
    let solid = |corner: [f64; 3], size: [f64; 3], body: &str| json!({"corner": corner, "length": size[0], "width": size[1], "height": size[2], "operation": "new", "body_name": body});
    for (name, p) in [
        ("Base", solid([-20.0, -70.0, -6.0], [170.0, 140.0, 5.0], "BaseB")),
        ("Block", solid([40.0, 45.0, -1.0], [90.0, 12.0, 11.5], "BlockB")),
        ("A1", solid([-6.0, -6.0, 0.0], [62.0, 12.0, 5.0], "A1B")),
        ("A2", solid([44.0, -5.0, 5.5], [52.0, 10.0, 5.0], "A2B")),
    ] {
        r("component.create", json!({"name": name}));
        r("solid.box", p);
        if name == "A2" {
            for x in [44, 96] {
                r(
                    "solid.cylinder",
                    json!({"base": [x, 0, 5.5], "axis": [0, 0, 1], "radius": 5, "height": 5, "operation": "join", "targets": ["A2B"]}),
                );
            }
        }
        r("component.activate", json!({"component": 0}));
    }
    r("occurrence.ground", json!({"occurrence": "Base:1", "grounded": true}));
    r("occurrence.ground", json!({"occurrence": "Block:1", "grounded": true}));
    let hinge = |a: &str, b: &str, x: f64, name: &str| json!({"type": "revolute", "a": a, "b": b, "at": {"occurrence": a, "point": [x, 0, 0], "z": [0, 0, 1]}, "name": name});
    r("joint.as_built", hinge("Base", "A1", 0.0, "H1"));
    r("joint.as_built", hinge("A1", "A2", 50.0, "H2"));
    r("joint.drive", json!({"joint": "H1", "value": 30}));
    r("joint.drive", json!({"joint": "H2", "value": -60}));
    r("contact.create", json!({"occurrences": ["A2", "Block"], "name": "AB"}));
    r("contact.enable_sets", json!({"enabled": true}));
    s
}

#[test]
fn a_ride_goes_on_with_the_pointer_where_the_arm_comes_to_lie_flat_on_the_block() {
    // A continuous drag of A2's point 20 along from its hinge, up to the block a millimetre a step: A2's
    // tip round rides the face until A2 lies flat on it (the point at (50, 40)), then the pointer goes
    // on left above the face. There the touch is the block's corner on A2's side, and the point goes
    // down and left as A2 turns about it: with the pointer, a step at a time, never much further than
    // the pointer went.
    let mut s = arm_and_block();
    clear(&mut s);
    let start = place(&s, "A2", Vec3::new(70.0, 0.0, 8.0));
    let mut path: Vec<(f64, f64)> =
        (1..=32).map(|k| f64::from(k) / 32.0).map(|f| (start.x + (52.0 - start.x) * f, start.y + (46.0 - start.y) * f)).collect();
    path.extend((1..=10).map(|k| (52.0 - f64::from(k), 46.0)));
    let point = |r: &Value| r["point"].as_array().map(|p| p.iter().filter_map(Value::as_f64).collect::<Vec<_>>()).unwrap_or_default();
    let (mut last, mut pointer) = (vec![start.x, start.y, start.z], (start.x, start.y));
    let mut turned = false;
    counts::curves(true);
    for to in path {
        // The point given anew each frame from where it is now, as a drag does.
        let at = place(&s, "A2", Vec3::new(70.0, 0.0, 8.0));
        let r = run(
            &mut s,
            "joint.reach",
            json!({"occurrence": "A2", "at": [at.x, at.y, at.z], "point": [to.0, to.1, 8.0], "slide": true, "continuous": true}),
        );
        clear(&mut s);
        let p = point(&r);
        assert_eq!(p.len(), 3, "{r}");
        let (moved, went) = ((p[0] - last[0]).det_hypot(p[1] - last[1]).det_hypot(p[2] - last[2]), (to.0 - pointer.0).det_hypot(to.1 - pointer.1));
        assert!(
            moved <= 1.6 * went + 1e-6,
            "{to:?}: the point moved {moved} mm, the pointer {went}
{r}"
        );
        // Left of where A2 lies flat, a step that stood still would leave the pointer behind.
        if to.1 == 46.0 && to.0 <= 51.0 {
            assert!(followed(&r), "{to:?}: {r}");
            assert!(
                p[0] < last[0] - 0.25 * went,
                "{to:?}: the point went from {last:?} to {p:?}
{r}"
            );
            turned |= value(&mut s, "H1") + value(&mut s, "H2") < -5.0;
        }
        (last, pointer) = (p, to);
    }
    assert!(turned, "A2 never turned about the block's corner");
}
