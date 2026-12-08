//! `joint.reach` with `slide` where parts lie flat against each other: a block pushes another that it
//! meets square on, face to face. Each drag run riding and as today's slide (curves off).

use serde_json::Value;
use solidcraft_derive::json;
use solidcraft_kernel::api::record::Vec3;

use super::slide_tests::clear;
use super::tests::{place, run};
use crate::Session;
use crate::cmd::motion::contact_ride::counts;

/// A joint's values as joint.list gives them (degrees, mm).
fn values(s: &mut Session, joint: &str) -> Vec<f64> {
    let l = run(s, "joint.list", json!({"quiet": true}));
    l["joints"]
        .as_array()
        .and_then(|js| js.iter().find(|j| j["name"] == joint))
        .and_then(|j| j["values"].as_array())
        .map(|v| v.iter().map(|x| x["value"].as_f64().unwrap_or(f64::NAN)).collect())
        .unwrap_or_default()
}

/// `joint.reach` of `occ`'s point `at` (its own) to `to`, sliding, with curves on or off.
fn reach(s: &mut Session, occ: &str, at: Vec3, to: (f64, f64, f64), curves: bool) -> Value {
    counts::curves(curves);
    let at = place(s, occ, at);
    let r = run(s, "joint.reach", json!({"occurrence": occ, "at": [at.x, at.y, at.z], "point": [to.0, to.1, to.2], "slide": true}));
    counts::curves(true);
    r
}

/// Two blocks 24 x 40 on sliders along x, the second 0.001 past the first (its slider 0..10), face
/// to face square on, their sides on the same lines y ±20.
fn two_blocks() -> Session {
    let mut s = Session::default();
    let r = |s: &mut Session, cmd: &str, p: Value| {
        run(s, cmd, p);
    };
    r(&mut s, "component.create", json!({"name": "Base"}));
    r(&mut s, "solid.box", json!({"corner": [-20, -40, -6], "length": 120, "width": 80, "height": 5, "operation": "new", "body_name": "BaseB"}));
    r(&mut s, "component.activate", json!({"component": 0}));
    for (name, x) in [("B1", 0.0), ("B2", 24.001)] {
        r(&mut s, "component.create", json!({"name": name}));
        r(
            &mut s,
            "solid.box",
            json!({"corner": [x, -20, 0], "length": 24, "width": 40, "height": 8, "operation": "new", "body_name": format!("{name}B")}),
        );
        r(&mut s, "component.activate", json!({"component": 0}));
    }
    r(&mut s, "occurrence.ground", json!({"occurrence": "Base:1", "grounded": true}));
    r(
        &mut s,
        "joint.as_built",
        json!({"type": "slider", "a": "Base:1", "b": "B1:1", "name": "S1", "at": {"occurrence": "Base:1", "point": [0, 0, 0], "z": [1, 0, 0]}}),
    );
    r(
        &mut s,
        "joint.as_built",
        json!({"type": "slider", "a": "Base:1", "b": "B2:1", "name": "S2", "at": {"occurrence": "Base:1", "point": [24.001, 0, 0], "z": [1, 0, 0]}, "limits": [[0, 10]]}),
    );
    r(&mut s, "contact.create", json!({"occurrences": ["B1", "B2"], "name": "BB"}));
    r(&mut s, "contact.enable_sets", json!({"enabled": true}));
    s
}

#[test]
fn a_block_pushes_a_block_it_meets_face_to_face() {
    for curves in [false, true] {
        let mut s = two_blocks();
        clear(&mut s);
        for k in 1..=14 {
            reach(&mut s, "B1", Vec3::new(12.0, 0.0, 4.0), (12.0 + f64::from(k), 0.0, 4.0), curves);
            clear(&mut s);
            let (s1, s2) = (values(&mut s, "S1")[0], values(&mut s, "S2")[0]);
            // The first with the pointer until the second is at the end of its slider; the second
            // pushed ahead of it, clear of it by no more than it was at the start.
            let want = f64::from(k).min(10.001);
            assert!((s1 - want).abs() < 2e-3, "step {k} (curves {curves}): S1 {s1}, want {want}");
            let gap = 0.001 + s2 - s1;
            assert!(gap > 0.0 && gap <= 0.001 + 1e-9, "step {k} (curves {curves}): gap {gap} (S1 {s1}, S2 {s2})");
            assert!(s2 <= 10.0 + 1e-9, "step {k} (curves {curves}): S2 {s2}");
        }
    }
}
