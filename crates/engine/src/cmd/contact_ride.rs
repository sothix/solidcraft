//! Following a stored contact curve (P4, stage 2). Once a `joint.reach` with `slide` on has ended
//! held on a touch of two flat parts that two joint values move ([`contact_curves`]), the next steps
//! go along that touch's curve instead of driving into the touch and holding it
//! ([`contact_slide`]). A step that rides takes the plain reach's values (where the reach goes with
//! no touch): where they move the two apart to the clear side, it leaves the curve and is today's
//! step. Else the reach is solved on the curve: the plain values where only one of the two values
//! moves the point (where both do, the curve's tangent as a motion link of a copy of the design, round
//! by round, kept off for now: [`FOLLOW_BOTH`]), the curve followed to there (across smooth knots onto
//! the next piece, at a corner decided by the piece beyond; stopped at a corner, a fold, a
//! limit, or a second touch of a pair one of the two values moves), the place settled onto the touch
//! exactly, the way checked against the other pairs of the contact sets, and the end checked as a
//! slide's end is (the design's own solve places every part as the rig had it, nothing passes into
//! anything). Anything it can't do gives today's step, and `SOLIDCRAFT_CONTACT_CURVES=0` turns it off.
//!
//! What it rides on is kept in the session ([`Riding`], never saved, never undone) with a proof that
//! the design is the one the step left: the design and model a step ended on, held weakly (no other
//! can take their address while they are remembered, so the same address is the same design,
//! unchanged). Where that fails, the curve's fingerprint and its pose check (`ContactCurves::verify`)
//! and the two values as the step left them keep it; else it is dropped and the next stop joins again.
use std::sync::{Arc, PoisonError, Weak};

use cad_geom::det::DetMath;
use solidcraft_doc::joints::{self, MotionLink};
use solidcraft_doc::{Document, Mat, ModelState, apply_point};
use solidcraft_geom::prelude::*;

use super::contact_curves::{
    Clip, Coord, Curve, Dir, End, Fix, Ground, Kind, NoSettle, Rig, Slope, TARGET_BANDS, Where, fingerprint, free_values, limits_of, motions_in,
};
use super::contact_sweep::{ContactGeometry, MemberKey, Spent, member_pair};
use crate::Session;
use crate::schema::joints::{ContactStop, HeldTouch, SlideReport};

/// How far a plain reach may move the two to the clear side (touch bands, the gap's first-order change)
/// and still be followed along the curve: further, it leaves the curve.
const LEAVE_BANDS: f64 = 0.1;
/// Most pieces of a curve one step goes along.
const PIECES: usize = 8;
/// Most rounds of the reach solved on the curve, and most times a step builds on where the curve ends.
const ROUNDS: usize = 4;
const BUILDS: usize = 32;
/// A round of the reach that brings the point no nearer than this (mm) ends them.
const GAINS: f64 = 1e-9;
/// A reach that wants the leading value this near (rad or mm) to where it is moves it no more.
const STILL: f64 = 1e-12;
/// Most an angle of the two changes between two places the other pairs are checked at (rad): a point
/// then goes no more than [`ARC`] times as far as between them.
const STRETCH: f64 = 0.05;
const ARC: f64 = 1.02;
/// How far ahead of where a step ends the curve is built (scaled mm), and the most nodes a step
/// builds; and how many nodes it is built each way when a drag first joins it.
const AHEAD: f64 = 2.0;
const BUILD: usize = 8;
const JOIN_NODES: usize = 4;
/// How near (scaled mm) where a drive stopped is to a curve to join it.
const JOIN_NEAR: f64 = 1e-3;
/// How far (rad or mm) a value is moved to see whether it moves the point a reach takes.
const NUDGE: f64 = 1e-4;
/// The cosine of the turn between two pieces at a knot past which a step goes on: a sharper turn is a
/// corner (a second place of the two parts takes over), where nothing is left free.
const SMOOTH: f64 = 0.9999;
/// Whether a step follows a curve where both values move the point the reach takes (the reach solved
/// on the curve by its tangent as a motion link, round by round). Off: on the linkage's handle drags it
/// ended farther from the target than today's slide (up to 28 mm after a few steps), so such a step
/// is today's slide until the reach on the curve is solved better (stage 3).
const FOLLOW_BOTH: bool = false;
/// How near (rad or mm) a value is to what a step left for the next to go on from it.
const SAME_VALUE: f64 = 1e-12;
/// Most placements a check of the way against a second touch makes.
const SCAN_PLACEMENTS: usize = 400;
/// Halvings that find a second touch along the way.
const SCAN_STEPS: usize = 40;

/// Whether a reach that slides follows stored curves (`SOLIDCRAFT_CONTACT_CURVES=0` turns it off).
pub(crate) fn curves_on() -> bool {
    #[cfg(test)]
    if counts::OFF.with(std::cell::Cell::get) {
        return false;
    }
    !solidcraft_geom::env::var_os("CONTACT_CURVES").is_some_and(|v| v == "0")
}

/// What another pair of the contact sets is moved by.
#[derive(Clone, Debug)]
enum Moved {
    /// Nothing that moves: its gap never changes.
    Never,
    /// One value: it may stop the step (a second touch).
    One(Coord),
    /// Two values or more, or not flat, or not known: the way is only proved clear.
    Many(Vec<Coord>),
    Any,
}

/// Another pair of bodies of the contact sets, watched along the way.
#[derive(Clone)]
struct Watch {
    bodies: (usize, usize),
    names: (String, String),
    moved: Moved,
    /// Where it was measured last: every body's frame, and the gap there.
    at: Option<(Vec<Mat>, f64)>,
}

/// The touch a drag rides on, kept in the session between its steps.
pub(crate) struct Riding {
    fingerprint: u64,
    pair: (u64, u64),
    coords: [Coord; 2],
    /// The two parts, as a contact stop names them.
    names: (String, String),
    /// Where on the curve the last step ended, and the two values it left.
    at: Where,
    values: [f64; 2],
    /// The gap held: as the drive left it where the drag joined the curve.
    gap: f64,
    /// The design and model the last step ended on.
    doc: Weak<Document>,
    model: Weak<ModelState>,
    /// The contact geometry of the whole design, and the other pairs of it.
    geometry: ContactGeometry,
    watches: Vec<Watch>,
    /// A copy of the design with one motion link more (the curve's tangent), for the reach on the curve.
    trial: Option<Box<Document>>,
    /// Which of the two values move the point of an occurrence (by its path).
    grab: Option<(u64, Vec<u64>, [bool; 2])>,
}

/// What a step that followed a curve did.
pub(crate) struct Rode {
    pub(crate) report: SlideReport,
    pub(crate) stop: Option<ContactStop>,
    pub(crate) moved: Vec<u64>,
    /// The touch ended at a knot (the move is to the clear side of the piece beyond): today's drive
    /// takes the rest of the step from where the ride left it.
    pub(crate) left: bool,
}

/// Counts for tests: drives that find stops, and placements of a step that rode.
#[cfg(test)]
pub(crate) mod counts {
    use std::cell::Cell;

    thread_local! {
        static DRIVES: Cell<usize> = const { Cell::new(0) };
        static RIDES: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
        /// Curves off for this test's thread, as `SOLIDCRAFT_CONTACT_CURVES=0` turns them off.
        pub(crate) static OFF: Cell<bool> = const { Cell::new(false) };
    }

    pub(crate) fn curves(on: bool) {
        OFF.with(|c| c.set(!on));
    }

    pub(crate) fn drive() {
        DRIVES.with(|c| c.set(c.get() + 1));
    }

    pub(crate) fn rode(placements: usize) {
        RIDES.with(|c| c.set((c.get().0 + 1, c.get().1 + placements)));
    }

    /// Drives made, and steps that rode with the placements they made, since the last call.
    pub(crate) fn take() -> (usize, (usize, usize)) {
        (DRIVES.with(|c| c.replace(0)), RIDES.with(|c| c.replace((0, 0))))
    }
}

/// Gives up on following the curve (`None`): today's step. A test run says why.
fn no<T>(why: &str) -> Option<T> {
    #[cfg(test)]
    println!("ride: no: {why}");
    let _ = why;
    None
}

fn values_of(s: &Session, coords: &[Coord; 2]) -> Option<[f64; 2]> {
    let v = |&(id, i): &Coord| s.doc.assembly.joints.iter().find(|j| j.id == id).and_then(|j| j.values.get(i).copied());
    Some([v(&coords[0])?, v(&coords[1])?])
}

fn same_values(a: [f64; 2], b: [f64; 2]) -> bool {
    (a[0] - b[0]).abs() <= SAME_VALUE && (a[1] - b[1]).abs() <= SAME_VALUE
}

/// The riding state of the session, where it still holds for the design as it stands; dropped
/// otherwise.
pub(crate) fn take(s: &mut Session) -> Option<Box<Riding>> {
    let rd = s.contact_ride.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner).take()?;
    let model = s.model.state();
    if std::ptr::eq(rd.doc.as_ptr(), Arc::as_ptr(&s.doc)) && std::ptr::eq(rd.model.as_ptr(), Arc::as_ptr(&model)) {
        return Some(rd);
    }
    // Another design: the same in all the curve is built from, with the two values as left.
    let fp = fingerprint(s);
    if fp != rd.fingerprint || !values_of(s, &rd.coords).is_some_and(|v| same_values(v, rd.values)) {
        return no("the design changed");
    }
    let store = s.contact_curves.clone();
    let store = store.lock().unwrap_or_else(PoisonError::into_inner);
    let i = store.find(fp, rd.pair, &rd.coords)?;
    store.verify_in(s, i, fp, Some(&rd.geometry)).then_some(rd)
}

/// Keeps `rd` in the session for the next step where the design still has the two values it left
/// (the last of the step's changes made), with the proof taken now.
pub(crate) fn keep(s: &mut Session, rd: Option<Box<Riding>>) {
    let kept = rd.and_then(|mut rd| {
        let now = values_of(s, &rd.coords)?;
        if !same_values(now, rd.values) {
            return no("the step moved the two values off the curve");
        }
        rd.values = now;
        rd.doc = Arc::downgrade(&s.doc);
        rd.model = Arc::downgrade(&s.model.state());
        Some(rd)
    });
    *s.contact_ride.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner) = kept;
}

/// A step that starts riding `rd`: `None` (and `s` as it was) where it leaves the curve or can't
/// follow it, for today's step.
pub(crate) fn ride(s: &mut Session, asked: &joints::Reach, plain: &joints::Reached, rd: Box<Riding>) -> Option<(Rode, Box<Riding>)> {
    let store = s.contact_curves.clone();
    let mut store = store.lock().unwrap_or_else(PoisonError::into_inner);
    let i = store.find(rd.fingerprint, rd.pair, &rd.coords)?;
    let Kind::Curve(curve) = &mut store.entry_mut(i)?.kind else { return None };
    step(s, asked, plain, rd, curve)
}

/// After a reach's drive stopped on `stop` (where `s` stands): the curve of the two, where two of the
/// design's free values move them, joined where it stands, and the rest of the step along it. `None`
/// (and `s` as it was) where there is none or it can't follow it: today's slide.
pub(crate) fn join(s: &mut Session, asked: &joints::Reach, plain: &joints::Reached, stop: &ContactStop) -> Option<(Rode, Box<Riding>)> {
    let candidates = free_values(s)?;
    let geometry = ContactGeometry::new(s).ok()?;
    let fp = fingerprint(s);
    let store = s.contact_curves.clone();
    let mut store = store.lock().unwrap_or_else(PoisonError::into_inner);
    let i = match store.find_or_start_in(s, stop, &candidates, fp, Some(&geometry)) {
        Ok(i) => i,
        Err(e) => return no(&format!("not covered: {e:?}")),
    };
    let entry = store.entry_mut(i)?;
    let (pair, coords) = (entry.pair, entry.coords.clone());
    let Kind::Curve(curve) = &mut entry.kind else { return no("one value or none moves the two") };
    let coords: [Coord; 2] = [*coords.first()?, *coords.get(1)?];
    let values = values_of(s, &coords)?;
    let ground = Ground::of(s);
    let mut rig = Rig::new_in(&ground, s, &curve.pair, &coords, Some(&geometry)).ok()?;
    let limits = limits_of(&s.doc, &coords);
    if curve.segments() == 0 {
        for dir in [Dir::Forward, Dir::Back] {
            curve.extend_in(&mut rig, &limits, dir, JOIN_NODES);
        }
    }
    let (at, off) = curve.locate(values)?;
    if off > JOIN_NEAR {
        return no("where it stopped is not on the curve");
    }
    let gap = match rig.gap_at(&values) {
        Some(super::contact_curves::At::Clear(g)) => g,
        _ => return no("where it stopped is not clear"),
    };
    let names = (curve.pair.names.0.clone(), curve.pair.names.1.clone());
    // Which of the two move the point the reach takes, before the rest is made ready.
    let grab = movers(&mut rig, asked, values)?;
    if grab == [true, true] && !FOLLOW_BOTH {
        return no("both values move the point");
    }
    drop(rig);
    let watches = watches(s, &geometry, pair, &candidates);
    let rd = Box::new(Riding {
        fingerprint: fp,
        pair,
        coords,
        names,
        at,
        values,
        gap,
        doc: Weak::new(),
        model: Weak::new(),
        geometry,
        watches,
        trial: None,
        grab: Some((asked.occurrence, asked.path.clone(), grab)),
    });
    step(s, asked, plain, rd, curve)
}

/// The other pairs of bodies of the contact sets than `pair`'s, and what moves each.
fn watches(s: &Session, geometry: &ContactGeometry, pair: (u64, u64), candidates: &[Coord]) -> Vec<Watch> {
    let pair = (MemberKey::Occurrence(pair.0), MemberKey::Occurrence(pair.1));
    let mut moved_by: Vec<((MemberKey, MemberKey), Moved)> = Vec::new();
    let mut out = Vec::new();
    for (a, b, x, y) in geometry.pair_list() {
        let key = member_pair(&x.0, &y.0);
        if key == pair {
            continue;
        }
        let moved = match moved_by.iter().find(|(k, _)| *k == key) {
            Some((_, m)) => m.clone(),
            None => {
                let m = match (&x.0, &y.0) {
                    (MemberKey::Occurrence(xa), MemberKey::Occurrence(yb)) => {
                        let named = super::contact_curves::Pair { a: *xa, b: *yb, names: (x.1.clone(), y.1.clone()) };
                        match motions_in(s, &named, candidates, Some(geometry)) {
                            Ok(m) => match m.moving.as_slice() {
                                [] => Moved::Never,
                                [(c, _)] => Moved::One(*c),
                                more => Moved::Many(more.iter().map(|(c, _)| *c).collect()),
                            },
                            Err(_) => Moved::Any,
                        }
                    }
                    // A body of the design itself: what moves it against the other is not worked out.
                    _ => Moved::Any,
                };
                moved_by.push((key, m.clone()));
                m
            }
        };
        out.push(Watch { bodies: (a, b), names: (x.1.clone(), y.1.clone()), moved, at: None });
    }
    out
}

/// The whole turns to add to the curve's values at `w` to bring them to the design's `values`.
fn turns(curve: &Curve, w: Where, values: [f64; 2]) -> Option<[f64; 2]> {
    let at = curve.point(w)?;
    let mut shift = [0.0; 2];
    for (k, p) in curve.periods.iter().enumerate() {
        if let Some(p) = p {
            shift[k] = p * ((values[k] - at[k]) / p).round();
        }
    }
    Some(shift)
}

fn fix(c: usize, v: f64) -> Fix {
    if c == 0 { Fix::P(v) } else { Fix::Q(v) }
}

/// Where the point the reach takes is, where the rig stands.
fn point_of(rig: &Rig, asked: &joints::Reach) -> Option<solidcraft_kernel::api::record::Vec3> {
    let doc = &rig.session().doc;
    let world = if asked.path.is_empty() { joints::occurrence_world(doc, asked.occurrence) } else { doc.path_placement(&asked.path)?.1 };
    Some(apply_point(&world, asked.point))
}

/// The scaled length of the curve built ahead of `w` going `dir` (up to `enough`).
fn ahead(curve: &Curve, w: Where, dir: Dir, enough: f64) -> f64 {
    if curve.closed {
        return f64::INFINITY;
    }
    let (lo, hi) = curve.span();
    let scaled = |at: [f64; 2]| [at[0] * curve.scale[0], at[1] * curve.scale[1]];
    let mut length = 0.0;
    let mut i = match dir {
        Dir::Forward => w.seg + 1,
        Dir::Back => w.seg,
    };
    let mut last = curve.point(w).map(scaled);
    while length < enough && (lo..=hi).contains(&i) {
        let (Some(n), Some(l)) = (curve.node(i), last) else { break };
        let x = scaled(n.at);
        length += (x[0] - l[0]).det_hypot(x[1] - l[1]);
        last = Some(x);
        i += if dir == Dir::Forward { 1 } else { -1 };
    }
    length
}

/// How a step along the curve ended.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ending {
    /// Where the reach wants it.
    There,
    /// At a knot where the curve turns: nothing is left free.
    Corner,
    /// At a limit of one of the two values (0, 1): with the touch held, nothing else moves.
    Limit(usize),
    /// Where the value it follows turns back.
    Fold,
    /// At a second touch: a pair one of the two values moves ([`Watch`] `k`).
    Second(usize),
    /// At a corner whose piece beyond the move is to the clear side of: the touch ends there.
    Leaves,
}

/// What a step does at a knot it stands at.
enum AtKnot {
    /// The move is to the clear side of every piece it could go on along: the touch ends.
    Leave,
    /// On along this piece, away from the knot.
    Go(Where),
    /// It presses into the pieces, and along none of them does the reach get nearer.
    Stuck,
}

/// The hair segment of the knot `w` stands at, if it stands at one.
fn knot_of(curve: &Curve, w: Where) -> Option<i64> {
    let is = |h: i64| curve.node(h).is_some_and(|n| n.knot);
    if is(w.seg) {
        Some(w.seg)
    } else if w.u >= 1.0 - 1e-12 && is(w.seg + 1) {
        Some(w.seg + 1)
    } else if w.u <= 1e-12 && is(w.seg - 1) {
        Some(w.seg - 1)
    } else {
        None
    }
}

/// The pieces either side of the knot whose hair segment is `h`: the earlier one's end (going on along it
/// goes back) and the later one's start (forward), those that are built.
fn knot_sides(curve: &Curve, h: i64) -> Vec<(Where, Dir)> {
    [(Where { seg: h - 1, u: 1.0 }, Dir::Back), (Where { seg: h + 1, u: 0.0 }, Dir::Forward)]
        .into_iter()
        .filter(|(w, _)| curve.point(*w).is_some())
        .collect()
}

/// At a knot, of `sides` (a place on a piece at the knot and the way along it away from the knot): the
/// wanted move `want - at` to the clear side of all of them leaves; else on along the first it presses
/// into along which the reach (`wants`: the leading value and where the reach on that piece wants it)
/// goes on away from the knot; else stuck.
fn decide(curve: &Curve, sides: &[(Where, Dir)], want: [f64; 2], at: [f64; 2], band: f64, mut wants: impl FnMut(Where) -> Option<(usize, f64)>) -> Option<AtKnot> {
    let mut pressed = false;
    for &(w, d) in sides {
        let side = curve.clear_side(w)?;
        if side[0] * (want[0] - at[0]) + side[1] * (want[1] - at[1]) > LEAVE_BANDS * band {
            continue;
        }
        pressed = true;
        let (l, t) = wants(w)?;
        let away = curve.tangent(w)?[l] * if d == Dir::Forward { 1.0 } else { -1.0 };
        if away * (t - at[l]) > 0.0 {
            return Some(AtKnot::Go(w));
        }
    }
    Some(if pressed { AtKnot::Stuck } else { AtKnot::Leave })
}

/// What the check of a stretch of the way found.
enum Way {
    Clear,
    /// A second touch: the leading value where it is met, by the watch.
    Stop(f64, usize),
}

/// The step itself (see the module).
fn step(s: &mut Session, asked: &joints::Reach, plain: &joints::Reached, mut rd: Box<Riding>, curve: &mut Curve) -> Option<(Rode, Box<Riding>)> {
    let ground = Ground::of(s);
    let mut rig = Rig::new_in(&ground, s, &curve.pair, &curve.coords, Some(&rd.geometry)).ok()?;
    let coords = curve.coords;
    let limits = limits_of(&s.doc, &coords);
    let v0 = values_of(s, &coords)?;
    let band = curve.target / TARGET_BANDS;
    // Which of the two move the point it takes (the rig as the design stands).
    let movers = match &rd.grab {
        Some((occ, path, m)) if *occ == asked.occurrence && *path == asked.path => *m,
        _ => {
            let m = movers(&mut rig, asked, v0)?;
            rd.grab = Some((asked.occurrence, asked.path.clone(), m));
            m
        }
    };
    let wanted = |(id, i): Coord, now: f64| plain.values.get(&id).and_then(|q| q.get(i)).copied().unwrap_or(now);
    let want = [wanted(coords[0], v0[0]), wanted(coords[1], v0[1])];
    let both = movers == [true, true];
    if movers == [false, false] {
        return no("neither value moves the point");
    }
    if both && !FOLLOW_BOTH {
        return no("both values move the point");
    }
    // The other values the reach moves: the plain reach's, or the reach's on the curve round by round.
    let start: Vec<(u64, Vec<f64>)> = plain.values.keys().filter_map(|id| Some((*id, s.doc.assembly.joints.iter().find(|j| j.id == *id)?.values.clone()))).collect();
    let mut extra: Vec<(u64, Vec<f64>)> = plain.values.iter().map(|(id, q)| (*id, q.clone())).collect();
    if both && rd.trial.is_none() {
        let mut d = (*s.doc).clone();
        d.assembly.links.push(MotionLink {
            a: coords[0].0,
            ia: coords[0].1,
            b: coords[1].0,
            ib: coords[1].1,
            ratio: 0.0,
            offset: 0.0,
            coupling: None,
            lift: Vec::new(),
            carried_cam: false,
        });
        rd.trial = Some(Box::new(d));
    }
    let state = s.model.state();
    let mut w = rd.at;
    let mut ending = Ending::There;
    let mut stuck = false;
    let single = if movers[0] { 0 } else { 1 };
    match knot_of(curve, w) {
        // Away to the clear side: it leaves the curve.
        None => {
            let side = curve.clear_side(w)?;
            if side[0] * (want[0] - v0[0]) + side[1] * (want[1] - v0[1]) > LEAVE_BANDS * band {
                return no("it moves away from the touch");
            }
        }
        // Standing at a knot: whichever piece the state names, both are tried.
        Some(h) => {
            let sides = knot_sides(curve, h);
            let trial = &mut rd.trial;
            let wants = |p: Where| -> Option<(usize, f64)> {
                if !both {
                    return Some((single, want[single]));
                }
                let l = lead(curve, p)?;
                let t = reach_on_tangent(trial.as_deref_mut()?, s, &state, asked, curve, p, &coords, l, v0, &extra)?.0;
                Some((l, t))
            };
            match decide(curve, &sides, want, v0, band, wants)? {
                AtKnot::Leave => return no("it moves away from the touch (at a knot)"),
                AtKnot::Go(p) => w = p,
                AtKnot::Stuck => {
                    stuck = true;
                    if sides.len() == 2 && smooth(curve, sides[0].0, sides[1].0) == Some(false) {
                        ending = Ending::Corner;
                    }
                }
            }
        }
    }
    let mut leader = if both { lead(curve, w)? } else { single };
    let target0 = want[leader];
    let mut target = target0;
    let mut at = v0;
    let mut shift = turns(curve, w, v0)?;
    let mut dir = Dir::Forward;
    let mut pieces: Vec<(u32, Option<Vec<Mat>>)> = vec![(curve.node(w.seg)?.piece, None)];
    // Where a ride where both values move the point crossed a knot: the place, the miss there, and
    // whether it is a corner.
    let mut knot_back: Option<([f64; 2], f64, bool)> = None;
    let mut settled: Option<[f64; 2]> = None;
    let mut miss = f64::INFINITY;
    let (mut rounds, mut builds) = (0, 0);
    let mut crossed: Option<Dir> = None;
    let mut limited: Option<usize> = None;
    let mut frames_at = rd.geometry.frames(s).ok()?;
    for _ in 0..if stuck { 0 } else { PIECES * ROUNDS } {
        // Where the reach wants the leading value: on the curve's tangent here, where both move the point.
        if both {
            rounds += 1;
            if rounds > ROUNDS {
                break;
            }
            leader = lead(curve, w)?;
            let trial = rd.trial.as_deref_mut()?;
            let (t, found) = reach_on_tangent(trial, s, &state, asked, curve, w, &coords, leader, at, &extra)?;
            if (t - at[leader]).abs() <= STILL && settled.is_some() {
                break;
            }
            target = t;
            extra = found;
        }
        rig.set_extra(extra_at(&start, &extra, if both { 1.0 } else { fraction(v0[leader], at[leader], target0) }));
        let Some(t) = curve.tangent(w) else { return no("no tangent") };
        dir = if t[leader] * (target - at[leader]) >= 0.0 { Dir::Forward } else { Dir::Back };
        let lim = shifted(&limits, shift);
        let adv = curve.advance(w, fix(leader, target - shift[leader]), &lim)?;
        let mut adv = adv;
        if adv.clip == Some(Clip::End) {
            builds += 1;
            rig.set_extra(Vec::new());
            let built = curve.extend_in(&mut rig, &lim, dir, BUILD);
            if let (0, End::Limit { coord, value }) = (built.added, built.end) {
                // Built to a limit: it stops there.
                adv.clip = Some(Clip::Limit(coord));
                adv.at[coord] = value;
            } else if built.added == 0 || builds > BUILDS {
                return no(&format!("the curve is built no further ({:?}, {} builds)", built.end, builds));
            } else {
                continue;
            }
        }
        let mut next = [adv.at[0] + shift[0], adv.at[1] + shift[1]];
        // The way there, against the other pairs.
        rig.set_extra(extra_at(&start, &extra, if both { 1.0 } else { fraction(v0[leader], next[leader], target0) }));
        let (way, frames) = match check_way(&mut rig, curve, &mut rd, w, shift, leader, at, next, &frames_at) {
            Some(x) => x,
            None => return no("the way can't be proved clear of the other pairs"),
        };
        frames_at = frames;
        let clip = match way {
            Way::Clear => adv.clip,
            Way::Stop(t, k) => {
                // Short of it, where the second touch is met.
                let short = curve.advance(w, fix(leader, t - shift[leader]), &lim)?;
                next = [short.at[0] + shift[0], short.at[1] + shift[1]];
                at = next;
                ending = Ending::Second(k);
                break;
            }
        };
        w = adv.to;
        at = next;
        shift = turns(curve, w, at)?;
        if clip != Some(Clip::Knot) {
            crossed = None;
        }
        match clip {
            None => {
                if !both {
                    break;
                }
                // Settled where this round's reach wants it, and whether it got nearer.
                rig.set_extra(extra.clone());
                let x = settle(curve, &mut rig, leader, at, rd.gap)?;
                let now = point_of(&rig, asked)?.dist(asked.to);
                if now > miss - GAINS && settled.is_some() {
                    break;
                }
                // Past a knot and no nearer than at it: back to the knot.
                if let Some((kv, km, corner)) = knot_back.take()
                    && now > km - GAINS
                {
                    at = kv;
                    pieces.pop();
                    if corner {
                        ending = Ending::Corner;
                    }
                    break;
                }
                (miss, at, settled) = (now, x, Some(x));
                w = curve.locate(at)?.0;
                shift = turns(curve, w, at)?;
            }
            Some(Clip::Knot) => {
                // Where both move the point and the reach on the next piece asks back over the knot it
                // just crossed, the knot is as near as it gets.
                if crossed.is_some_and(|d| d != dir) {
                    pieces.pop();
                    if knot_back.is_some_and(|k| k.2) {
                        ending = Ending::Corner;
                    }
                    break;
                }
                if past_knot(curve, w, dir).is_none() {
                    rig.set_extra(Vec::new());
                    curve.extend_in(&mut rig, &lim, dir, BUILD);
                }
                // (Built on, the curve's nodes keep their places: `w` stays where it was.)
                let Some(past) = past_knot(curve, w, dir) else { return no("a knot at the end of what is built") };
                // On along the next piece where the curve runs on smoothly (a round running into an
                // edge). Where it turns (a corner): the move to the clear side of the piece beyond ends
                // the touch there; else on along it where the reach goes on along it, else nothing is
                // left free.
                let corner = !smooth(curve, w, past)?;
                if corner {
                    let trial = &mut rd.trial;
                    let (from, x) = (at, &extra);
                    let wants = |p: Where| -> Option<(usize, f64)> {
                        if !both {
                            return Some((single, target0));
                        }
                        let l = lead(curve, p)?;
                        let t = reach_on_tangent(trial.as_deref_mut()?, s, &state, asked, curve, p, &coords, l, from, x)?.0;
                        Some((l, t))
                    };
                    match decide(curve, &[(past, dir)], want, at, band, wants)? {
                        AtKnot::Leave => {
                            ending = Ending::Leaves;
                            break;
                        }
                        AtKnot::Stuck => {
                            ending = Ending::Corner;
                            break;
                        }
                        AtKnot::Go(..) => {}
                    }
                }
                if both {
                    rig.set_extra(extra.clone());
                    rig.place(&at);
                    knot_back = Some((at, point_of(&rig, asked)?.dist(asked.to), corner));
                }
                crossed = Some(dir);
                pieces.push((curve.node(if dir == Dir::Forward { past.seg } else { past.seg + 1 })?.piece, Some(frames_at.clone())));
                w = past;
                at = curve.point(w).map(|x| [x[0] + shift[0], x[1] + shift[1]])?;
                if both {
                    rounds = 0;
                    settled = None;
                    miss = f64::INFINITY;
                }
            }
            Some(Clip::Fold) => {
                ending = Ending::Fold;
                break;
            }
            Some(Clip::Limit(c)) => {
                limited = Some(c);
                ending = Ending::Limit(c);
                break;
            }
            Some(Clip::End) | Some(Clip::NotOnCurve) => return no("off the curve"),
        }
    }
    // Onto the touch exactly, with the other values the reach moves.
    let f = fraction(v0[leader], at[leader], target0);
    rig.set_extra(extra_at(&start, &extra, if both { 1.0 } else { f }));
    // At a limit, with the limited value held there.
    let end = settle(curve, &mut rig, limited.unwrap_or(leader), at, rd.gap)?;
    let rode = commit(s, &mut rig, &rd, curve, ending, &pieces, f)?;
    #[cfg(test)]
    counts::rode(rig.placements);
    // Where it ends, for the next step; and the curve built on ahead of it.
    rd.at = curve.locate(end)?.0;
    rd.values = values_of(s, &coords)?;
    rig.set_extra(Vec::new());
    if ahead(curve, rd.at, dir, AHEAD) < AHEAD {
        let lim = shifted(&limits, turns(curve, rd.at, rd.values)?);
        curve.extend_in(&mut rig, &lim, dir, BUILD);
    }
    Some((rode, rd))
}

/// Which of the two values (at `v0`) move the point the reach takes, the rig placed there after.
fn movers(rig: &mut Rig, asked: &joints::Reach, v0: [f64; 2]) -> Option<[bool; 2]> {
    rig.place(&v0);
    let p0 = point_of(rig, asked)?;
    let mut m = [false; 2];
    for (k, slot) in m.iter_mut().enumerate() {
        let mut x = v0;
        x[k] += NUDGE;
        // One that opens a loop counts as moving it.
        *slot = !rig.place(&x) || point_of(rig, asked).is_none_or(|p| p.dist(p0) > 1e-9);
    }
    rig.place(&v0);
    Some(m)
}

/// The design's limits of the two values in the curve's own turns.
fn shifted(limits: &[Option<(f64, f64)>; 2], shift: [f64; 2]) -> [Option<(f64, f64)>; 2] {
    [limits[0].map(|(lo, hi)| (lo - shift[0], hi - shift[0])), limits[1].map(|(lo, hi)| (lo - shift[1], hi - shift[1]))]
}

/// Whether the curve runs on without a turn through the knot between `a` and `b` (a step's place at
/// it and past it): by the normals of the knot's two nodes (unit, scaled).
fn smooth(curve: &Curve, a: Where, b: Where) -> Option<bool> {
    let (lo, hi) = (a.seg.min(b.seg) - 1, a.seg.max(b.seg) + 1);
    let i = (lo..=hi).find(|i| curve.node(*i).is_some_and(|n| n.knot))?;
    let (x, y) = (curve.node(i)?.normal, curve.node(i + 1)?.normal);
    Some(x[0] * y[0] + x[1] * y[1] >= SMOOTH)
}

/// The value that leads at `w`: the one the curve's slope is finite in.
fn lead(curve: &Curve, w: Where) -> Option<usize> {
    Some(match curve.slope(w)? {
        Slope::DqDp(_) => 0,
        Slope::DpDq(_) => 1,
    })
}

/// How far (0..1) the leading value got from `from` toward `to` at `now`.
fn fraction(from: f64, now: f64, to: f64) -> f64 {
    if to == from { 1.0 } else { ((now - from) / (to - from)).clamp(0.0, 1.0) }
}

/// The values of the reach's other joints `f` of the way from `start` to `end`.
fn extra_at(start: &[(u64, Vec<f64>)], end: &[(u64, Vec<f64>)], f: f64) -> Vec<(u64, Vec<f64>)> {
    if f >= 1.0 {
        return end.to_vec();
    }
    end.iter()
        .map(|(id, q)| {
            let from = start.iter().find(|(x, _)| x == id).map(|(_, v)| v.as_slice()).unwrap_or(q);
            (*id, q.iter().enumerate().map(|(i, b)| from.get(i).map_or(*b, |a| a + (b - a) * f)).collect())
        })
        .collect()
}

/// Past the knot an advance stopped at (`w`), going `dir`: the first place of the next piece.
fn past_knot(curve: &Curve, w: Where, dir: Dir) -> Option<Where> {
    let next = match dir {
        Dir::Forward => Where { seg: w.seg + 1, u: 0.0 },
        Dir::Back => Where { seg: w.seg - 1, u: 1.0 },
    };
    curve.point(next).map(|_| next)
}

/// The place on the curve with the leading value held (the other where the curve runs along it),
/// settled to the gap held. The rig stands there after it.
fn settle(curve: &Curve, rig: &mut Rig, leader: usize, at: [f64; 2], gap: f64) -> Option<[f64; 2]> {
    let mut x = match curve.settle_in(rig, fix(leader, at[leader]), at, Some(gap)) {
        Err(NoSettle::AlongTheLine) => curve.settle_in(rig, fix(1 - leader, at[1 - leader]), at, Some(gap)),
        r => r,
    };
    if let Ok(done) = &x
        && !(done.clear && (done.gap - gap).abs() <= super::contact_curves::SETTLE_TOL)
    {
        x = Err(NoSettle::NoRoot);
    }
    match x {
        Ok(done) => Some(done.at),
        Err(e) => no(&format!("settle: {e:?}")),
    }
}

/// The reach solved with the curve's tangent at `w` as a motion link of `trial` (a copy of the design,
/// the link last): the leading value it wants, and the values it gives every joint it moves.
#[allow(clippy::too_many_arguments)]
fn reach_on_tangent(
    trial: &mut Document,
    s: &Session,
    state: &ModelState,
    asked: &joints::Reach,
    curve: &Curve,
    w: Where,
    coords: &[Coord; 2],
    leader: usize,
    at: [f64; 2],
    extra: &[(u64, Vec<f64>)],
) -> Option<(f64, Vec<(u64, Vec<f64>)>)> {
    let t = curve.tangent(w)?;
    let follower = 1 - leader;
    let k = t[follower] / t[leader];
    if !k.is_finite() {
        return None;
    }
    for (j, d) in trial.assembly.joints.iter_mut().zip(&s.doc.assembly.joints) {
        j.values.clone_from(&d.values);
    }
    for (id, q) in extra {
        if let Some(j) = trial.assembly.joints.iter_mut().find(|j| j.id == *id) {
            j.values.clone_from(q);
        }
    }
    for (c, v) in coords.iter().zip(at) {
        let j = trial.assembly.joints.iter_mut().find(|j| j.id == c.0)?;
        *j.values.get_mut(c.1)? = v;
    }
    let link = trial.assembly.links.last_mut()?;
    (link.a, link.ia, link.b, link.ib) = (coords[leader].0, coords[leader].1, coords[follower].0, coords[follower].1);
    link.ratio = k;
    link.offset = at[follower] - k * at[leader];
    let r = joints::reach(trial, state, asked).ok()?;
    let wants = r.values.get(&coords[leader].0).and_then(|q| q.get(coords[leader].1)).copied().unwrap_or(at[leader]);
    let mut out: Vec<(u64, Vec<f64>)> = extra.to_vec();
    for (id, q) in &r.values {
        match out.iter_mut().find(|(x, _)| x == id) {
            Some((_, v)) => v.clone_from(q),
            None => out.push((*id, q.clone())),
        }
    }
    Some((wants, out))
}

/// The way from `from` to `to` (design values, `to` on the curve from `w` with the leading value
/// `leader`), against the other pairs: each pair a value that changes moves either proved clear (no
/// point of the two moves further toward the other than their gap where it was last measured), or,
/// for a pair one of the two values moves, the first place along the way where it stops the step.
/// `None` where a pair can't be proved clear. With the frames of the bodies at `to`.
#[allow(clippy::too_many_arguments)]
fn check_way(
    rig: &mut Rig,
    curve: &Curve,
    rd: &mut Riding,
    w: Where,
    shift: [f64; 2],
    leader: usize,
    from: [f64; 2],
    to: [f64; 2],
    frames_from: &[Mat],
) -> Option<(Way, Vec<Mat>)> {
    // The stretches: no angle of the two changes more than STRETCH on one.
    let turn = (0..2).filter(|k| curve.periods[*k].is_some()).map(|k| (to[k] - from[k]).abs()).fold(0.0, f64::max);
    let parts = ((turn / STRETCH).ceil() as usize).clamp(1, 64);
    let lim = [None, None];
    let mut last = (from, frames_from.to_vec());
    for k in 1..=parts {
        let t = from[leader] + (to[leader] - from[leader]) * k as f64 / parts as f64;
        let x = if k == parts { to } else { curve.advance(w, fix(leader, t - shift[leader]), &lim).map(|a| [a.at[0] + shift[0], a.at[1] + shift[1]])? };
        rig.place(&x);
        let frames = rd.geometry.frames(rig.session()).ok()?;
        let moving = |c: &Coord| {
            let i = curve.coords.iter().position(|x| x == c);
            i.is_some_and(|i| last.0[i] != x[i])
        };
        for (n, watch) in rd.watches.iter_mut().enumerate() {
            let watched = match &watch.moved {
                Moved::Never => false,
                Moved::One(c) => moving(c) || !curve.coords.contains(c),
                Moved::Many(cs) => cs.iter().any(|c| moving(c) || !curve.coords.contains(c)),
                Moved::Any => true,
            };
            if !watched || clear_between(&rd.geometry, watch, &last.1, &frames)? {
                continue;
            }
            match &watch.moved {
                Moved::One(c) if curve.coords.contains(c) => {
                    if let Some(stop) = second_touch(rig, curve, &rd.geometry, watch, w, shift, leader, (last.0[leader], &last.1), (t, &frames))? {
                        let at = rd.geometry.frames(rig.session()).ok()?;
                        return Some((Way::Stop(stop, n), at));
                    }
                }
                _ => return None,
            }
        }
        last = (x, frames);
    }
    Some((Way::Clear, last.1))
}

/// Whether no point of the watched pair moves further toward the other between `from` and `to` (and
/// from where it was measured last) than their gap there, less a touch band: measured again at `from`
/// where the bound from the last measure does not prove it.
fn clear_between(geometry: &ContactGeometry, watch: &mut Watch, from: &[Mat], to: &[Mat]) -> Option<bool> {
    let band = geometry.touch_band();
    let step = ARC * geometry.relative_travel(watch.bodies, from, to)?;
    if let Some((frames, gap)) = &watch.at
        && geometry.relative_travel(watch.bodies, frames, from)? + step < gap - band
    {
        return Some(true);
    }
    let gap = geometry.pair_gap(watch.bodies, from).ok()?;
    watch.at = Some((from.to_vec(), gap));
    if step < gap - band {
        return Some(true);
    }
    // And from the far end.
    let far = geometry.pair_gap(watch.bodies, to).ok()?;
    Some(gap > band && far > band && gap + far - 2.0 * band > step)
}

/// Along the curve from `(a, frames_a)` to `(b, frames_b)` (the leading value), where the watched pair
/// (one of the two values moves it) first comes within the target gap of a curve
/// ([`TARGET_BANDS`] touch bands) or nearer than it is at `a` where it is that near already: the
/// leading value there, from the clear side. `None` inside where the way is clear of it; `None` outer
/// where it can't be told.
#[allow(clippy::too_many_arguments)]
fn second_touch(
    rig: &mut Rig,
    curve: &Curve,
    geometry: &ContactGeometry,
    watch: &Watch,
    w: Where,
    shift: [f64; 2],
    leader: usize,
    (a, frames_a): (f64, &[Mat]),
    (b, frames_b): (f64, &[Mat]),
) -> Option<Option<f64>> {
    let band = geometry.touch_band();
    let gap_a = geometry.pair_gap(watch.bodies, frames_a).ok()?;
    let level = (TARGET_BANDS * band).min(gap_a);
    let lim = [None, None];
    let p0 = rig.placements;
    let at = |rig: &mut Rig, t: f64| -> Option<(f64, Vec<Mat>)> {
        let x = curve.advance(w, fix(leader, t - shift[leader]), &lim)?.at;
        rig.place(&[x[0] + shift[0], x[1] + shift[1]]);
        let frames = geometry.frames(rig.session()).ok()?;
        Some((geometry.pair_gap(watch.bodies, &frames).unwrap_or(0.0), frames))
    };
    let gap_b = geometry.pair_gap(watch.bodies, frames_b).unwrap_or(0.0);
    // Stretches from `a` on, each passed where its gaps leave more than the pair's travel along it,
    // else halved; one too short to halve again ends where its far end is below the level.
    let mut stack = vec![((a, gap_a, frames_a.to_vec()), (b, gap_b, frames_b.to_vec()))];
    while let Some(((ta, ga, fa), (tb, gb, fb))) = stack.pop() {
        if rig.placements - p0 > SCAN_PLACEMENTS {
            return None;
        }
        let travel = ARC * geometry.relative_travel(watch.bodies, &fa, &fb)?;
        if ga - level + gb - level > travel && ga >= level && gb > level {
            continue;
        }
        if travel < 4.0 * band {
            if gb > level {
                continue;
            }
            // Between `ta` (at or above the level) and `tb` (below): where it crosses it.
            let (mut lo, mut hi) = (ta, tb);
            for _ in 0..SCAN_STEPS {
                let mid = 0.5 * (lo + hi);
                if at(rig, mid)?.0 > level { lo = mid } else { hi = mid }
            }
            return Some(Some(lo));
        }
        let mid = 0.5 * (ta + tb);
        let (gm, fm) = at(rig, mid)?;
        stack.push(((mid, gm, fm.clone()), (tb, gb, fb)));
        stack.push(((ta, ga, fa), (mid, gm, fm)));
    }
    Some(None)
}

/// The step's end to the design: the rig's values; the design's own solve must place every part where
/// the rig has them, and nothing may pass into anything there. `None`, and the design as it was, else.
fn commit(s: &mut Session, rig: &mut Rig, rd: &Riding, curve: &Curve, ending: Ending, pieces: &[(u32, Option<Vec<Mat>>)], fraction: f64) -> Option<Rode> {
    let was = (s.doc.clone(), s.pending_moves.clone(), s.exploded.clone(), s.pending_move_records.clone());
    let back = |s: &mut Session| (s.doc, s.pending_moves, s.exploded, s.pending_move_records) = was.clone();
    let t = rig.session();
    let mut moved = Vec::new();
    let doc = s.doc_mut();
    for j in &mut doc.assembly.joints {
        if let Some(tj) = t.doc.assembly.joints.iter().find(|x| x.id == j.id)
            && tj.values != j.values
        {
            j.values.clone_from(&tj.values);
            moved.push(j.id);
        }
    }
    super::super::joints::place_grounded(s, &joints::Held::new());
    if !super::contact_slide::same_places(&super::positions(s), &super::positions(t)) {
        back(s);
        return no("the design's own solve places the parts elsewhere");
    }
    if !rd.geometry.overlaps(s, &mut Spent::default(), true).is_ok_and(|o| o.is_empty()) {
        back(s);
        return no("where it ends, parts pass into each other");
    }
    let frames = rd.geometry.frames(s).ok()?;
    let mut held: Vec<HeldTouch> = Vec::new();
    for (k, (piece, at)) in pieces.iter().enumerate() {
        // Each piece measured where it was left: the last where the step ends.
        let at = if k + 1 == pieces.len() { &frames } else { at.as_ref().unwrap_or(&frames) };
        let Some(info) = curve.pieces.get(*piece as usize) else { continue };
        if let Some(h) = super::contact_slide::held_touch(s, &rd.geometry, at, &info.touch, info.bodies.clone())
            && held.last() != Some(&h)
        {
            held.push(h);
        }
    }
    if held.is_empty() {
        back(s);
        return no("the touch is not one a slide holds");
    }
    let mut report =
        SlideReport { held, stopped_by_feature_end: None, nothing_left_free: None, stopped_by_held_loop: None, followed_curve: Some(true) };
    let names = |a: &str, b: &str| [a.to_string(), b.to_string()];
    let stop = match ending {
        Ending::There | Ending::Leaves => None,
        Ending::Corner => {
            report.nothing_left_free = Some(names(&rd.names.0, &rd.names.1));
            Some(ContactStop { a: rd.names.0.clone(), b: rd.names.1.clone(), fraction })
        }
        Ending::Fold | Ending::Limit(_) => {
            // As a slide reports it: the hold's loop does not close past there.
            let h = report.held.last()?;
            let (a, b) = (h.a.clone(), h.b.clone());
            report.stopped_by_held_loop = Some(names(&a, &b));
            Some(ContactStop { a, b, fraction: 1.0 })
        }
        Ending::Second(k) => {
            let watch = rd.watches.get(k)?;
            report.nothing_left_free = Some(names(&watch.names.0, &watch.names.1));
            Some(ContactStop { a: watch.names.0.clone(), b: watch.names.1.clone(), fraction })
        }
    };
    Some(Rode { report, stop, moved, left: ending == Ending::Leaves })
}

/// Whether `contact_curves` stores are of one design: for tests.
#[cfg(test)]
pub(crate) fn entries(s: &Session) -> Vec<u64> {
    let store = s.contact_curves.lock().unwrap_or_else(PoisonError::into_inner);
    let store: &super::contact_curves::ContactCurves = &store;
    store.entries().iter().map(|e| e.fingerprint).collect()
}

/// Whether the session rides a curve now: for tests.
#[cfg(test)]
pub(crate) fn riding(s: &Session) -> bool {
    s.contact_ride.lock().unwrap_or_else(std::sync::PoisonError::into_inner).is_some()
}
