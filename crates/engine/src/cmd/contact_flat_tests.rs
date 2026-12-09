//! `joint.reach` with `slide` where parts lie flat against each other: a bar lying flat on a face
//! slides along it until it meets the shoulder at the face's end, and a block pushes another that
//! it meets square on, face to face. Each drag run riding and as today's slide (curves off).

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

/// A bar (x -45..-20, y 77..87, a round r 4 about its pin at (-45, 82), one r 5 at its free end)
/// lying flat on a grounded stop's face y 77 (x -60..30), on a pin in a slot along x; the stop's
/// shoulder (x 10..30) stands up past the face at its right end.
fn flat_bar() -> Session {
    let mut s = Session::default();
    let r = |s: &mut Session, cmd: &str, p: Value| {
        run(s, cmd, p);
    };
    r(&mut s, "component.create", json!({"name": "Base"}));
    r(&mut s, "solid.box", json!({"corner": [-70, -30, -6], "length": 180, "width": 140, "height": 5, "operation": "new", "body_name": "BaseB"}));
    r(&mut s, "component.activate", json!({"component": 0}));
    r(&mut s, "component.create", json!({"name": "Stop"}));
    r(&mut s, "solid.box", json!({"corner": [-60, 65, 0], "length": 90, "width": 12, "height": 5, "operation": "new", "body_name": "StopB"}));
    r(&mut s, "solid.box", json!({"corner": [10, 76.5, 0], "length": 20, "width": 8.5, "height": 5, "operation": "join", "targets": ["StopB"]}));
    r(&mut s, "component.activate", json!({"component": 0}));
    r(&mut s, "component.create", json!({"name": "Bar"}));
    r(&mut s, "solid.box", json!({"corner": [-45, 77, 0], "length": 25, "width": 10, "height": 5, "operation": "new", "body_name": "BarB"}));
    for (x, radius) in [(-45, 4), (-20, 5)] {
        r(
            &mut s,
            "solid.cylinder",
            json!({"base": [x, 82, 0], "axis": [0, 0, 1], "radius": radius, "height": 5, "operation": "join", "targets": ["BarB"]}),
        );
    }
    r(&mut s, "component.activate", json!({"component": 0}));
    r(&mut s, "occurrence.ground", json!({"occurrence": "Base:1", "grounded": true}));
    r(&mut s, "occurrence.ground", json!({"occurrence": "Stop:1", "grounded": true}));
    r(
        &mut s,
        "joint.as_built",
        json!({"type": "pin_slot", "a": "Base:1", "b": "Bar:1", "at": {"occurrence": "Base:1", "point": [-45, 82, 0], "z": [0, 0, 1], "x": [1, 0, 0]}, "name": "Pin"}),
    );
    r(&mut s, "contact.create", json!({"occurrences": ["Bar", "Stop"], "name": "BS"}));
    r(&mut s, "contact.enable_sets", json!({"enabled": true}));
    s
}

#[test]
fn a_bar_lying_flat_on_a_face_slides_along_it_to_the_shoulder() {
    for curves in [false, true] {
        let mut s = flat_bar();
        clear(&mut s);
        // Dragged by its free end along the face, a little down into it, 1 mm a step.
        let mut last = 0.0;
        for k in 1..=40 {
            let x = -20.0 + f64::from(k);
            reach(&mut s, "Bar", Vec3::new(-20.0, 82.0, 2.5), (x, 81.5, 2.5), curves);
            clear(&mut s);
            let v = values(&mut s, "Pin");
            let (angle, slide) = (v[0], v[1]);
            // Lying on the face, never turned into it; no step further than the pointer went.
            assert!((-1e-6..0.01).contains(&angle), "step {k} (curves {curves}): angle {angle}");
            assert!(slide >= last - 1e-9 && slide - last <= 1.0 + 1e-3, "step {k} (curves {curves}): slide {last} to {slide}");
            // Along with the pointer until its round end meets the shoulder (x 10: slide 25).
            let want = (f64::from(k)).min(25.0);
            assert!((slide - want).abs() < 2e-3, "step {k} (curves {curves}): slide {slide}, the pointer {want}");
            last = slide;
        }
    }
}

#[test]
fn a_bar_lying_flat_on_a_face_is_held_along_its_side_as_one_touch() {
    let mut s = flat_bar();
    clear(&mut s);
    for k in 1..=10 {
        let x = -20.0 + f64::from(k);
        counts::take();
        let r = reach(&mut s, "Bar", Vec3::new(-20.0, 82.0, 2.5), (x, 81.5, 2.5), false);
        let (drives, _) = counts::take();
        clear(&mut s);
        // Its corner at the pin's end and its round end, both on the face: listed as two touches.
        let held: Vec<(&str, &str)> = r["slid"]["held"]
            .as_array()
            .map(|h| h.iter().map(|t| (t["by"].as_str().unwrap_or(""), t["on"].as_str().unwrap_or(""))).collect())
            .unwrap_or_default();
        assert_eq!(held, [("corner", "edge"), ("arc", "edge")], "step {k}: {r}");
        // Held as the side from the start: the reach's own drive, the side's and, where the round
        // starts a hair past its end, the side's again with that taken as on it. Two places held one
        // after the other drove the corner alone first, then both, then each let go of.
        assert!(drives <= 3, "step {k}: {drives} drives");
        let slide = values(&mut s, "Pin")[1];
        assert!((slide - f64::from(k)).abs() < 2e-3, "step {k}: slide {slide}");
    }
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
