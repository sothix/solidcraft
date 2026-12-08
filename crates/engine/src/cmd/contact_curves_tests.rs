//! Contact curves (P4, stage 1) on the two-arm probes of the slide tests: the curves against the
//! hand formulas there, settled places to the exact gap, knots, folds, slices, the stops of a pair
//! one joint moves, and when what a session keeps goes stale.

use cad_geom::det::DetMath;
use serde_json::Value;
use solidcraft_derive::json;

use super::slide_tests::{A, B, Extra, FACE_X, K0, POCKET, RC, RP, RPIN, RS, S0, bisect, face_dist, probe, rot, sleeve};
use super::tests::run;
use crate::Session;
use crate::cmd::motion::contact_curves::{
    Clip, ContactCurves, Coord, Curve, Dir, End, Fix, Ground, Kind, NoSettle, Node, Pair, Slope, Stops, Uncovered, Where, fingerprint, limits_of,
    motions,
};
use crate::schema::joints::ContactStop;
use solidcraft_feature_contact::Shape;

fn coord(s: &Session, joint: &str) -> Coord {
    (s.doc.assembly.joints.iter().find(|j| j.name == joint).unwrap_or_else(|| panic!("no joint {joint}")).id, 0)
}

/// The occurrence named `name`, or its first instance.
fn occ(s: &Session, name: &str) -> String {
    s.doc
        .occurrences
        .iter()
        .find(|o| o.name == name || o.name.strip_prefix(name).is_some_and(|r| r.starts_with(':')))
        .map(|o| o.name.clone())
        .unwrap_or_else(|| panic!("no occurrence {name}"))
}

fn pair(s: &Session, a: &str, b: &str) -> Pair {
    let (a, b) = (occ(s, a), occ(s, b));
    Pair::named(s, &a, &b).unwrap_or_else(|| panic!("no pair {a} {b}"))
}

/// The curve of `a` and `b` in J's and H's hinges, started where the probe stands.
fn curve(s: &Session, a: &str, b: &str) -> Curve {
    let p = pair(s, a, b);
    let m = motions(s, &p, &[coord(s, "HJ"), coord(s, "HH")]).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(m.moving.len(), 2, "{m:?}");
    let scale = [m.moving[0].1, m.moving[1].1];
    Curve::start(s, &p, [coord(s, "HJ"), coord(s, "HH")], scale, [0.0, 0.0]).unwrap_or_else(|e| panic!("{e:?}"))
}

fn nodes(c: &Curve) -> Vec<Node> {
    let (lo, hi) = c.span();
    (lo..=hi).filter_map(|i| c.node(i).copied()).collect()
}

fn deg(at: [f64; 2]) -> (f64, f64) {
    (at[0].to_degrees(), at[1].to_degrees())
}

/// How far from the hand gap `d` the sleeve stands off H's edge (mm), J at `tj`° and H at `th`°.
fn off_edge(tj: f64, th: f64, d: f64) -> f64 {
    face_dist(tj, th) - RS - d
}

/// How far from the hand gap `d` the sleeve stands off H's catch.
fn off_catch(tj: f64, th: f64, d: f64) -> f64 {
    let (a, b) = (sleeve(tj), rot(K0, B, th));
    (a.0 - b.0).det_hypot(a.1 - b.1) - RS - RC - d
}

/// Where the sleeve's foot on H's edge is, as H's own y.
fn along(tj: f64, th: f64) -> f64 {
    rot(sleeve(tj), B, -th).1
}

/// The piece's kinds, sorted.
fn kinds(c: &Curve, n: &Node) -> (&'static str, &'static str) {
    let (x, y) = c.pieces[n.piece as usize].kinds();
    if x <= y { (x, y) } else { (y, x) }
}

/// Which of the probe's touches a node's pieces are: the sleeve (r 5) or the bump (r 1) against H's
/// left edge, or the sleeve against the catch (r 4).
fn what(c: &Curve, n: &Node) -> &'static str {
    let t = c.pieces[n.piece as usize].touch;
    let r = |s: &Shape| match s {
        Shape::Arc { radius, .. } => Some(*radius),
        _ => None,
    };
    let is = |x: Option<f64>, v: f64| x.is_some_and(|x| (x - v).abs() < 1e-6);
    // H's left edge, x 45.001 in its own frame.
    let edge = |s: &Shape| matches!(s, Shape::Edge { a, b } if (a.x - FACE_X).abs() < 1e-6 && (b.x - FACE_X).abs() < 1e-6);
    let (a, b) = (&t.a.shape, &t.b.shape);
    let pair = |f: &dyn Fn(&Shape) -> bool, g: &dyn Fn(&Shape) -> bool| (f(a) && g(b)) || (f(b) && g(a));
    if pair(&|s| is(r(s), RS), &edge) {
        "sleeve-edge"
    } else if pair(&|s| is(r(s), RS), &|s| is(r(s), RC)) {
        "sleeve-catch"
    } else if pair(&|s| is(r(s), 1.0), &edge) {
        "bump-edge"
    } else {
        "other"
    }
}

/// Mm the hand formulas may differ from a node or a settled place by.
const HAND: f64 = 1e-8;

#[test]
fn a_curve_on_an_edge_and_a_catch_is_the_hand_curve_and_settles_to_the_exact_gap() {
    let s = probe(Extra::None);
    let mut c = curve(&s, "J", "H");
    let d = c.target;
    // Two touch bands of the probe: well under its own 0.001 gap.
    assert!(d > 0.0 && d < 0.001, "{d}");
    let limits = limits_of(&s.doc, &c.coords);
    for dir in [Dir::Forward, Dir::Back] {
        let e = c.extend(&s, dir, 120).unwrap_or_else(|e| panic!("{e:?}"));
        assert!(e.added > 0, "{e:?}");
    }
    let (mut edge, mut catch) = (0, 0);
    for n in nodes(&c) {
        let (tj, th) = deg(n.at);
        match what(&c, &n) {
            "sleeve-edge" => {
                assert!(off_edge(tj, th, d).abs() < HAND, "edge node {tj} {th}: {}", off_edge(tj, th, d));
                edge += 1;
            }
            "sleeve-catch" => {
                assert!(off_catch(tj, th, d).abs() < HAND, "catch node {tj} {th}: {}", off_catch(tj, th, d));
                catch += 1;
            }
            _ => {}
        }
    }
    assert!(edge > 10 && catch > 10, "{edge} on the edge, {catch} on the catch");
    // Settled at values between nodes, held p and held q, from the look-up's guess and from guesses
    // off it: the exact gap to a nanometre, the same place whatever the guess.
    let mut settled = 0;
    let (lo, hi) = c.span();
    for i in (lo..hi).step_by(7) {
        let (Some(a), Some(b)) = (c.node(i), c.node(i + 1)) else { continue };
        if a.knot {
            continue;
        }
        let mid = [0.5 * (a.at[0] + b.at[0]), 0.5 * (a.at[1] + b.at[1])];
        let Some((w, _)) = c.locate(mid) else { continue };
        let Some(guess) = c.point(w) else { continue };
        for fix in [Fix::P(guess[0]), Fix::Q(guess[1])] {
            let first = match c.settle(&s, fix, guess) {
                Ok(x) => x,
                Err(NoSettle::AlongTheLine) => continue,
                Err(e) => panic!("{e:?} at {guess:?}"),
            };
            assert!((first.gap - d).abs() <= 1e-9 && first.placements <= 40, "{first:?}");
            assert!(first.clear && first.kinds.is_some(), "{first:?}");
            let (tj, th) = deg(first.at);
            let hand = match what(&c, a) {
                "sleeve-edge" => off_edge(tj, th, d),
                "sleeve-catch" => off_catch(tj, th, d),
                _ => 0.0,
            };
            assert!(hand.abs() < HAND, "{first:?}: {hand}");
            // A guess off the curve, either side, gives the same place.
            let other = match fix {
                Fix::P(_) => 1,
                Fix::Q(_) => 0,
            };
            for off in [2e-4, -2e-4] {
                let mut g = guess;
                g[other] += off;
                let again = c.settle(&s, fix, g).unwrap_or_else(|e| panic!("{e:?}"));
                // Both within the settle tolerance of the gap: as near as that allows.
                let rate = c.clear_side(w).map_or(0.0, |r| r[other].abs());
                assert!((again.at[other] - first.at[other]).abs() * rate <= 2.5e-9, "{again:?} {first:?}");
            }
            settled += 1;
        }
    }
    assert!(settled > 10, "{settled}");
    // The look-ups: where on the curve, its slope, the clear side, the pieces.
    let n = c.node(3).copied().unwrap_or_else(|| panic!("no node 3"));
    let (w, dist) = c.locate(n.at).unwrap_or_else(|| panic!("not found"));
    assert!(dist < 1e-9, "{dist}");
    let t = c.tangent(w).unwrap_or_else(|| panic!("no tangent"));
    match c.slope(w) {
        Some(Slope::DqDp(k)) => assert!((k - t[1] / t[0]).abs() < 1e-9 * (1.0 + k.abs())),
        Some(Slope::DpDq(k)) => assert!((k - t[0] / t[1]).abs() < 1e-9 * (1.0 + k.abs())),
        None => panic!("no slope"),
    }
    let side = c.clear_side(w).unwrap_or_else(|| panic!("no side"));
    // A step to the clear side opens the gap.
    let step = 1e-4 / (side[0].det_hypot(side[1]));
    let out = [n.at[0] + side[0] * step, n.at[1] + side[1] * step];
    let (tj, th) = deg(out);
    let open = match what(&c, &n) {
        "sleeve-catch" => off_catch(tj, th, d),
        "sleeve-edge" => off_edge(tj, th, d),
        _ => 1.0,
    };
    assert!(open > 0.0, "{open}");
    assert!(c.piece(w).is_some());
    // Advancing to a value further along stops at it or says why not.
    let to = n.at[0] - 0.01;
    let a = c.advance(w, Fix::P(to), &limits).unwrap_or_else(|| panic!("no advance"));
    match a.clip {
        None => assert!((a.at[0] - to).abs() < 1e-9, "{a:?}"),
        Some(why) => assert!(matches!(why, Clip::Knot | Clip::End | Clip::Fold), "{a:?}"),
    }
}

#[test]
fn a_round_running_into_a_straight_edge_is_a_knot_naming_both_pieces() {
    let s = probe(Extra::None);
    let mut c = curve(&s, "J", "H");
    let d = c.target;
    for dir in [Dir::Forward, Dir::Back] {
        for _ in 0..40 {
            let e = c.extend(&s, dir, 20).unwrap_or_else(|e| panic!("{e:?}"));
            let seam = |w: &[Node]| {
                w[0].knot
                    && [what(&c, &w[0]), what(&c, &w[1])].contains(&"sleeve-edge")
                    && [what(&c, &w[0]), what(&c, &w[1])].contains(&"sleeve-catch")
            };
            if e.added == 0 || nodes(&c).windows(2).any(seam) {
                break;
            }
        }
    }
    let all = nodes(&c);
    let seam = all
        .windows(2)
        .find(|w| {
            w[0].knot && [what(&c, &w[0]), what(&c, &w[1])].contains(&"sleeve-edge") && [what(&c, &w[0]), what(&c, &w[1])].contains(&"sleeve-catch")
        })
        .unwrap_or_else(|| panic!("no knot between the edge and the catch: {:?}", all.iter().map(|n| what(&c, n)).collect::<Vec<_>>()));
    let (x, y) = (seam[0], seam[1]);
    assert_ne!(x.piece, y.piece);
    // A hair apart.
    let apart = ((x.at[0] - y.at[0]) * c.scale[0]).det_hypot((x.at[1] - y.at[1]) * c.scale[1]);
    assert!(apart < 1e-8, "{apart}");
    // Where the sleeve's foot reaches the end of the edge, by hand: the two pieces' gaps agree to the
    // touch's own tie (a millionth of a mm) about there, so the seam is placed to about that.
    let (tj, _) = deg(x.at);
    let hand = bisect(|tj| along(tj, super::slide_tests::th_edge(tj, RS + d)) + 6.0, tj - 2.0, tj + 2.0);
    assert!((tj - hand).abs() < 0.01, "knot at {tj}°, by hand {hand}°");
    for n in [x, y] {
        let p = &c.pieces[n.piece as usize];
        assert_ne!(p.bodies.0, p.bodies.1);
    }
}

#[test]
fn a_second_round_meeting_the_edge_is_a_corner_knot() {
    // The bump on J's sleeve takes over from the sleeve on H's edge: the curve has a corner there.
    let s = probe(Extra::Bump);
    let mut c = curve(&s, "J", "H");
    let d = c.target;
    let bump = (43.0, 4.5);
    let bump_off = |tj: f64, th: f64| {
        let n = (-th.to_radians().det_cos(), -th.to_radians().det_sin());
        let (k, p) = (rot(bump, A, tj), rot((FACE_X, 0.0), B, th));
        (k.0 - p.0) * n.0 + (k.1 - p.1) * n.1 - 1.0 - d
    };
    let mut found = None;
    'grow: for dir in [Dir::Forward, Dir::Back] {
        for _ in 0..40 {
            let e = c.extend(&s, dir, 20).unwrap_or_else(|e| panic!("{e:?}"));
            for w in nodes(&c).windows(2) {
                let mut two = [what(&c, &w[0]), what(&c, &w[1])];
                two.sort_unstable();
                if w[0].knot && two == ["bump-edge", "sleeve-edge"] {
                    found = Some((w[0], w[1]));
                    break 'grow;
                }
            }
            if e.added == 0 {
                break;
            }
        }
    }
    let (x, y) = found.unwrap_or_else(|| panic!("no corner"));
    // At the corner both rounds are at the gap, by hand.
    for n in [x, y] {
        let (tj, th) = deg(n.at);
        assert!(off_edge(tj, th, d).abs() < 1e-7 && bump_off(tj, th).abs() < 1e-7, "{tj} {th}: {} {}", off_edge(tj, th, d), bump_off(tj, th));
    }
    // A real corner: the curve turns there.
    let (tx, ty) = ([x.normal[1], -x.normal[0]], [y.normal[1], -y.normal[0]]);
    let cos = tx[0] * ty[0] + tx[1] * ty[1];
    assert!(cos < 0.9999, "{cos}");
    assert_ne!(x.piece, y.piece);
}

#[test]
fn a_pin_in_a_pocket_is_traced_through_its_folds_round_a_closed_loop() {
    let s = probe(Extra::Cup);
    let mut c = curve(&s, "J", "Cup");
    let d = c.target;
    for _ in 0..60 {
        let e = c.extend(&s, Dir::Forward, 25).unwrap_or_else(|e| panic!("{e:?}"));
        if e.closed || e.added == 0 {
            break;
        }
    }
    assert!(c.closed, "{:?} {:?}", c.built(Dir::Forward), c.ends);
    let all = nodes(&c);
    for n in &all {
        let (tj, th) = deg(n.at);
        let (p, q) = (sleeve(tj), rot(POCKET, B, th));
        let off = (RP - RPIN - d) - (p.0 - q.0).det_hypot(p.1 - q.1);
        assert!(off.abs() < HAND, "{tj} {th}: {off}");
        assert_eq!(kinds(&c, n), ("arc", "concave"));
    }
    // It turns back in p and in q, twice each, and is traced on through.
    let turns = |k: usize| {
        let t: Vec<f64> = all.iter().map(|n| [n.normal[1], -n.normal[0]][k]).collect();
        t.windows(2).filter(|w| w[0] * w[1] < 0.0).count() + usize::from(t[0] * t[t.len() - 1] < 0.0)
    };
    assert_eq!((turns(0), turns(1)), (2, 2));
    // Where p turns back, p can't be held to settle; q can.
    let fold = all.iter().max_by(|a, b| a.at[0].total_cmp(&b.at[0])).copied().unwrap_or_else(|| panic!("empty"));
    let (w, _) = c.locate(fold.at).unwrap_or_else(|| panic!("not found"));
    let at = c.point(w).unwrap_or_else(|| panic!("no point"));
    assert_eq!(c.settle(&s, Fix::P(at[0]), at).err(), Some(NoSettle::AlongTheLine));
    let q = c.settle(&s, Fix::Q(at[1]), at).unwrap_or_else(|e| panic!("{e:?}"));
    assert!((q.gap - d).abs() <= 1e-9 && q.clear, "{q:?}");
    // Advancing p past the fold stops at it.
    let a = c.advance(w, Fix::P(at[0] + 0.01), &[None, None]).unwrap_or_else(|| panic!("no advance"));
    assert!(a.clip == Some(Clip::Fold) || a.to == w, "{a:?}");
    // Round the loop the nodes come back to the start.
    assert!(c.built(Dir::Forward).closed);
}

#[test]
fn a_curve_built_in_slices_has_the_nodes_of_one_long_trace() {
    let s = probe(Extra::None);
    let mut one = curve(&s, "J", "H");
    let mut sliced = curve(&s, "J", "H");
    assert_eq!(nodes(&one), nodes(&sliced));
    for dir in [Dir::Forward, Dir::Back] {
        one.extend(&s, dir, 60).unwrap_or_else(|e| panic!("{e:?}"));
        let want = one.built(dir).nodes;
        let mut calls = 0;
        while sliced.built(dir).nodes < want {
            let e = sliced.extend(&s, dir, 7).unwrap_or_else(|e| panic!("{e:?}"));
            calls += 1;
            assert!(e.added > 0, "{e:?}");
        }
        assert!(calls > 3, "{calls}");
    }
    let (lo, hi) = one.span();
    for i in lo..=hi {
        assert_eq!(one.node(i), sliced.node(i), "node {i}");
    }
    // Grown at both ends by slices called in turn, the same again.
    let mut turns = curve(&s, "J", "H");
    while turns.built(Dir::Forward).nodes < one.built(Dir::Forward).nodes || turns.built(Dir::Back).nodes < one.built(Dir::Back).nodes {
        for dir in [Dir::Back, Dir::Forward] {
            if turns.built(dir).nodes < one.built(dir).nodes {
                turns.extend(&s, dir, 5).unwrap_or_else(|e| panic!("{e:?}"));
            }
        }
    }
    for i in lo..=hi {
        assert_eq!(one.node(i), turns.node(i), "node {i}");
    }
}

#[test]
fn a_curve_stops_at_a_limit_and_goes_on_when_the_limit_moves() {
    let mut s = probe(Extra::None);
    run(&mut s, "joint.limits", json!({"joint": "HJ", "min": -3, "max": 3}));
    let mut c = curve(&s, "J", "H");
    let mut ended = None;
    for _ in 0..40 {
        let e = c.extend(&s, Dir::Forward, 20).unwrap_or_else(|e| panic!("{e:?}"));
        if e.end != End::Open {
            ended = Some(e.end);
            break;
        }
    }
    let Some(End::Limit { coord: 0, value }) = ended else { panic!("{ended:?}") };
    assert!((value.abs() - 3f64.to_radians()).abs() < 1e-12, "{value}");
    let tip = c.built(Dir::Forward).tip;
    assert!((tip[0] - value).abs() < 1e-12, "{tip:?}");
    let before = nodes(&c);
    // Wider limits: the same curve, on from where it stopped.
    run(&mut s, "joint.limits", json!({"joint": "HJ", "min": -6, "max": 6}));
    let e = c.extend(&s, Dir::Forward, 10).unwrap_or_else(|e| panic!("{e:?}"));
    assert!(e.added > 0, "{e:?}");
    let after = nodes(&c);
    assert_eq!(&after[..before.len()], &before[..]);
}

/// The probe's H outline (box and catch, in H's build frame): how far a point is outside it.
fn outside_h(p: (f64, f64)) -> f64 {
    let dx = (FACE_X - p.0).max(p.0 - (FACE_X + 8.0)).max(0.0);
    let dy = (-6.0 - p.1).max(p.1 - 34.0).max(0.0);
    let boxd = dx.det_hypot(dy);
    let catch = ((p.0 - K0.0).det_hypot(p.1 - K0.1) - RC).max(0.0);
    boxd.min(catch)
}

#[test]
fn the_stops_of_a_pair_one_joint_moves_are_the_hand_values() {
    let s = probe(Extra::Stop);
    let p = pair(&s, "H", "Stop");
    let m = motions(&s, &p, &[coord(&s, "HJ"), coord(&s, "HH")]).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(m.moving.iter().map(|x| x.0).collect::<Vec<_>>(), vec![coord(&s, "HH")]);
    assert!(m.placements >= 3, "{m:?}");
    let st = Stops::build(&s, &p, coord(&s, "HH"), m.moving[0].1).unwrap_or_else(|e| panic!("{e:?}"));
    assert!(!st.incomplete && st.coord == coord(&s, "HH") && st.placements > 0, "{st:?}");
    let d = st.target;
    let pin = (55.002, 10.0);
    let gap = |th: f64| outside_h(rot(pin, B, -th)) - 2.0 - d;
    let mut hand = Vec::new();
    let (lo, hi) = (st.range.0.to_degrees(), st.range.1.to_degrees());
    let n = 36_000;
    for k in 0..n {
        let (a, b) = (lo + (hi - lo) * f64::from(k) / f64::from(n), lo + (hi - lo) * f64::from(k + 1) / f64::from(n));
        if (gap(a) > 0.0) != (gap(b) > 0.0) {
            hand.push((bisect(gap, a, b), gap(b) > 0.0));
        }
    }
    assert!(hand.len() >= 2, "{hand:?}");
    let got: Vec<(f64, bool)> = st.values.iter().map(|v| (v.value.to_degrees(), v.rising)).collect();
    assert_eq!(got.len(), hand.len(), "{got:?} by hand {hand:?}");
    for ((v, r), (h, hr)) in got.iter().zip(&hand) {
        assert!((v - h).abs() < 1e-6 && r == hr, "{got:?} by hand {hand:?}");
    }
    for v in &st.values {
        assert!((v.gap - d).abs() <= 1e-9);
        assert!(v.piece.is_some());
    }
}

#[test]
fn what_the_session_keeps_for_a_pair_depends_on_how_many_joints_move_it() {
    let s = probe(Extra::Stop);
    let mut kept = ContactCurves::default();
    let stop = |a: &str, b: &str| ContactStop { a: occ(&s, a), b: occ(&s, b), fraction: 1.0 };
    // H and the grounded stop: J's hinge does not move them, H's does.
    let never = kept.find_or_start(&s, &stop("H", "Stop"), &[coord(&s, "HJ")]).unwrap_or_else(|e| panic!("{e:?}"));
    assert!(matches!(kept.entries()[never].kind, Kind::Never));
    let one = kept.find_or_start(&s, &stop("H", "Stop"), &[coord(&s, "HJ"), coord(&s, "HH")]).unwrap_or_else(|e| panic!("{e:?}"));
    assert!(matches!(kept.entries()[one].kind, Kind::Stops(_)));
    let two = kept.find_or_start(&s, &stop("J", "H"), &[coord(&s, "HJ"), coord(&s, "HH")]).unwrap_or_else(|e| panic!("{e:?}"));
    assert!(matches!(kept.entries()[two].kind, Kind::Curve(_)));
    // Asked again: the same entries.
    assert_eq!(kept.find_or_start(&s, &stop("J", "H"), &[coord(&s, "HJ"), coord(&s, "HH")]), Ok(two));
    assert_eq!(kept.find_or_start(&s, &stop("H", "Stop"), &[coord(&s, "HH")]), Ok(one));
    assert_eq!(kept.entries().len(), 3);
    // A memory cap keeps the one used last.
    kept.keep_within(0);
    assert_eq!(kept.entries().len(), 1);
    assert!(matches!(kept.entries()[0].kind, Kind::Stops(_)));
}

/// A probe with a curve built and kept in the session, and its fingerprint.
fn kept(extra: Extra) -> (Session, u64) {
    let s = probe(extra);
    let stop = ContactStop { a: occ(&s, "J"), b: occ(&s, "H"), fraction: 1.0 };
    let cands = [coord(&s, "HJ"), coord(&s, "HH")];
    let curves = s.contact_curves.clone();
    let mut kept = curves.lock().unwrap_or_else(|e| e.into_inner());
    let i = kept.find_or_start(&s, &stop, &cands).unwrap_or_else(|e| panic!("{e:?}"));
    if let Some(e) = kept.entry_mut(i)
        && let Kind::Curve(c) = &mut e.kind
    {
        c.extend(&s, Dir::Forward, 5).unwrap_or_else(|e| panic!("{e:?}"));
    }
    drop(kept);
    let f = fingerprint(&s);
    (s, f)
}

/// Whether the curve kept in `s` is still good: its fingerprint and its pose where it was built.
fn still_good(s: &Session) -> bool {
    let kept = s.contact_curves.lock().unwrap_or_else(|e| e.into_inner());
    kept.entries().len() == 1 && kept.verify(s, 0)
}

#[test]
fn joint_values_and_limits_leave_a_curve_and_edits_throw_it_away() {
    let keep: [(&str, Value); 4] = [
        ("joint.drive", json!({"joint": "HJ", "value": -5})),
        ("joint.drive", json!({"joint": "HH", "value": 7})),
        ("joint.limits", json!({"joint": "HH", "min": -10, "max": 10})),
        ("joint.limits", json!({"joint": "HJ", "min": -30, "max": 30})),
    ];
    for (cmd, p) in keep {
        let (mut s, f) = kept(Extra::None);
        run(&mut s, cmd, p.clone());
        assert_eq!(fingerprint(&s), f, "{cmd} {p}");
        assert!(still_good(&s), "{cmd} {p}");
    }
    let stale: [(&str, Value); 4] = [
        ("contact.edit", json!({"set": "JH", "suppressed": true})),
        ("joint.edit", json!({"joint": "HJ", "offset": 1})),
        ("joint.edit", json!({"joint": "HH", "suppressed": true})),
        ("solid.box", json!({"length": 2, "width": 2, "height": 2, "corner": [0, 0, 20], "operation": "new", "body_name": "Extra"})),
    ];
    for (cmd, p) in stale {
        let (mut s, f) = kept(Extra::None);
        run(&mut s, cmd, p.clone());
        assert_ne!(fingerprint(&s), f, "{cmd} {p}");
        assert!(!still_good(&s), "{cmd} {p}");
        // Found again, the old one is thrown away first.
        let fresh = fingerprint(&s);
        let mut kept = s.contact_curves.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(kept.forget_stale(fresh), 1);
    }
}

#[test]
fn a_guess_in_overlap_is_settled_from_the_clear_side_or_refused() {
    let s = probe(Extra::None);
    let mut c = curve(&s, "J", "H");
    c.extend(&s, Dir::Back, 20).unwrap_or_else(|e| panic!("{e:?}"));
    let (lo, _) = c.span();
    let n = c.node(lo / 2).copied().unwrap_or_else(|| panic!("no node"));
    let (w, _) = c.locate(n.at).unwrap_or_else(|| panic!("not found"));
    let side = c.clear_side(w).unwrap_or_else(|| panic!("no side"));
    for deep in [1e-4, 1e-3, 0.01] {
        // H held, J's guess moved into H.
        let guess = [n.at[0] - side[0].signum() * deep, n.at[1]];
        let x = c.settle(&s, Fix::Q(n.at[1]), guess).unwrap_or_else(|e| panic!("{deep}: {e:?}"));
        assert!((x.gap - c.target).abs() <= 1e-9 && x.clear, "{x:?}");
        assert!((x.at[0] - n.at[0]).abs() < 1e-9, "{x:?} {n:?}");
    }
    // So deep that nothing near is clear: refused, not a wrong place.
    let guess = [n.at[0] - side[0].signum() * 1.5, n.at[1]];
    let r = c.settle(&s, Fix::Q(n.at[1]), guess);
    assert!(matches!(r, Err(NoSettle::NoRoot)) || r.as_ref().is_ok_and(|x| (x.gap - c.target).abs() <= 1e-9 && x.clear), "{r:?}");
}

#[test]
fn parts_not_of_one_set_are_not_covered() {
    let mut s = probe(Extra::None);
    let hh = coord(&s, "HH");
    let p = pair(&s, "J", "H");
    run(&mut s, "contact.edit", json!({"set": "JH", "suppressed": true}));
    assert_eq!(Curve::start(&s, &p, [coord(&s, "HJ"), hh], [1.0, 1.0], [0.0, 0.0]).err(), Some(Uncovered::NotAPair));
}

#[test]
fn the_hand_formulas_here_are_the_probes() {
    // The sleeve 0.001 off H's edge and the pin 0.001 off the pocket's wall as built.
    assert!((off_edge(0.0, 0.0, 0.001)).abs() < 1e-12);
    let (p, q) = (sleeve(0.0), rot(POCKET, B, 0.0));
    assert!(((RP - RPIN) - (p.0 - q.0).det_hypot(p.1 - q.1) - 0.001).abs() < 1e-12);
    assert!((outside_h(S0) - (FACE_X - S0.0)).abs() < 1e-12);
    assert!((off_catch(22.0, super::slide_tests::th_catch(22.0, RS + RC + 0.001, -24.6), 0.001)).abs() < 1e-9);
}

/// A cam (a disc r 10 at the origin, turning about (3, 0): "HC") and an arm turning about
/// `ARM` ("HA") whose pin r 2 (at (0, 12.001), over the arm's own layer) rides on it, 0.001 off it as
/// built.
const ARM: (f64, f64) = (-30.0, 12.001);
const CAM_PIVOT: (f64, f64) = (3.0, 0.0);

fn cam() -> Session {
    let mut s = Session::default();
    let mut r = |cmd: &str, p: Value| {
        run(&mut s, cmd, p);
    };
    r("component.create", json!({"name": "Base"}));
    r("solid.box", json!({"length": 80, "width": 60, "height": 4, "corner": [-40, -30, -10], "operation": "new", "body_name": "BaseB"}));
    r("component.activate", json!({"component": 0}));
    r("occurrence.ground", json!({"occurrence": "Base:1", "grounded": true}));
    r("component.create", json!({"name": "Cam"}));
    r("solid.cylinder", json!({"radius": 10, "height": 3.5, "base": [0, 0, 0], "axis": [0, 0, 1], "operation": "new", "body_name": "CamB"}));
    r("component.activate", json!({"component": 0}));
    r("component.create", json!({"name": "Arm"}));
    r("solid.box", json!({"length": 30, "width": 4, "height": 4, "corner": [-30, 10.001, 4], "operation": "new", "body_name": "ArmB"}));
    r("solid.cylinder", json!({"radius": 2, "height": 8, "base": [0, 12.001, 0], "axis": [0, 0, 1], "operation": "join", "targets": ["ArmB"]}));
    r("component.activate", json!({"component": 0}));
    let hinge = |b: &str, (x, y): (f64, f64), name: &str| json!({"type": "revolute", "a": "Base", "b": b, "at": {"occurrence": "Base", "point": [x, y, 0], "z": [0, 0, 1]}, "name": name});
    r("joint.as_built", hinge("Cam", CAM_PIVOT, "HC"));
    r("joint.as_built", hinge("Arm", ARM, "HA"));
    r("contact.create", json!({"occurrences": ["Arm", "Cam"], "name": "AC"}));
    r("contact.enable_sets", json!({"enabled": true}));
    s
}

#[test]
fn a_curve_round_a_whole_turn_closes_a_turn_on_from_where_it_started() {
    // The cam turns right round with the pin on it: the curve comes back to its start with the cam's
    // angle a turn on, the arm's where it was.
    let s = cam();
    let p = pair(&s, "Arm", "Cam");
    let coords = [coord(&s, "HA"), coord(&s, "HC")];
    let m = motions(&s, &p, &coords).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(m.moving.len(), 2, "{m:?}");
    let mut c = Curve::start(&s, &p, coords, [m.moving[0].1, m.moving[1].1], [0.0, 0.0]).unwrap_or_else(|e| panic!("{e:?}"));
    let d = c.target;
    for _ in 0..100 {
        let e = c.extend(&s, Dir::Forward, 50).unwrap_or_else(|e| panic!("{e:?}"));
        if e.closed || e.added == 0 {
            break;
        }
    }
    assert!(c.closed, "{:?} {:?}", c.built(Dir::Forward), c.ends);
    let turn = 2.0 * std::f64::consts::PI;
    assert!(c.wrap[0] == 0.0 && (c.wrap[1].abs() - turn).abs() < 1e-12, "{:?}", c.wrap);
    // The closing segment runs into the first node a turn on.
    let (lo, hi) = c.span();
    let first = c.node(lo).copied().unwrap_or_else(|| panic!("no first"));
    let end = c.point(Where { seg: hi, u: 1.0 }).unwrap_or_else(|| panic!("no end"));
    assert!((end[0] - first.at[0]).abs() < 1e-12 && (end[1] - first.at[1] - c.wrap[1]).abs() < 1e-12, "{end:?} {first:?}");
    // On the hand curve all the way round.
    for n in nodes(&c) {
        let (pin, centre) = (rot((0.0, 12.001), ARM, n.at[0].to_degrees()), rot((0.0, 0.0), CAM_PIVOT, n.at[1].to_degrees()));
        let off = (pin.0 - centre.0).det_hypot(pin.1 - centre.1) - 12.0 - d;
        assert!(off.abs() < HAND, "{:?}: {off}", deg(n.at));
    }
    // A place a turn off is the same place.
    let n = c.node(lo + 5).copied().unwrap_or_else(|| panic!("no node"));
    let (w, dist) = c.locate([n.at[0], n.at[1] - turn]).unwrap_or_else(|| panic!("not found"));
    assert!(dist < 1e-9 && w.seg == lo + 5 && w.u.abs() < 1e-6, "{w:?} {dist}");
    // Advancing the cam on past the last node goes on round, a turn on.
    let last = c.node(hi).copied().unwrap_or_else(|| panic!("no last"));
    let (w, _) = c.locate(last.at).unwrap_or_else(|| panic!("not found"));
    let want = first.at[1] + c.wrap[1] + 0.1 * c.wrap[1].signum();
    let ahead = c.advance(w, Fix::Q(want), &[None, None]).unwrap_or_else(|| panic!("no advance"));
    assert!(ahead.clip.is_none() && (ahead.at[1] - want).abs() < 1e-9, "{ahead:?}");
    let settled = c.settle(&s, Fix::Q(ahead.at[1]), ahead.at).unwrap_or_else(|e| panic!("{e:?}"));
    assert!((settled.gap - d).abs() <= 1e-9 && settled.clear, "{settled:?}");
    // The same on a rig laid out once, as a drag would keep it.
    let ground = Ground::of(&s);
    let mut rig = c.rig(&ground, &s).unwrap_or_else(|e| panic!("{e:?}"));
    let again = c.settle_in(&mut rig, Fix::Q(ahead.at[1]), ahead.at, None).unwrap_or_else(|e| panic!("{e:?}"));
    assert_eq!(again.at, settled.at);
}
