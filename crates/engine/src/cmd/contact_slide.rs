//! A reach that slides along what stops it (`joint.reach` `slide`). Where a reach with contact sets
//! on stops on two flat parts touching, and the touch is a round or a corner on an edge or on a
//! round, the touch is held for the rest of the step as a joint of a trial copy of the design (a
//! point on a plane, or a point on a cylinder: the distance between them kept), the reach is solved
//! again on that copy and driven the rest of the way, closing the loops through the held touch at
//! every position checked. Only joint values go back to the design, and only where the design's own
//! solve puts every part where the trial had it. The held joints are gone at the end of the step:
//! the next starts from where this one ended, as any reach does.
//!
//! While a touch is held, the gaps between its two parts leave it out (`ContactGeometry::hold`),
//! and every position the drive takes has it at the distance held with both its points on their
//! features; where a point runs off the end of its edge or round, the drive stops there. Anything
//! that goes otherwise gives the reach as it was without sliding.
//!
//! A part lying flat on another touches it in two places at once: a stop on a second place of a
//! pair already held holds that place too. Where both places are on one straight edge of the other
//! part, the side between them is held on the edge as one touch: its distance and its direction kept,
//! free to slide along the edge (a corner held alone straight below a pivot keeps its distance only
//! to the square of the turn). A touch only pushes: where the touches held leave
//! nothing that moves toward the target, or stop the reach short on their loops, the slide lets go
//! of one of them (each tried in turn, the one that gets the point nearest kept) and goes on with the
//! rest. A touch let go of is checked for contact again like any other place of the two parts:
//! the drive stops where they meet there.
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::f64::consts::TAU;
use std::sync::Arc;

use cad_geom::det::DetMath;
use solidcraft_doc::joints::{self, Joint, JointExprs, JointKind, JointOrigin, Snap};
use solidcraft_doc::{Document, Mat, apply_point, apply_vector, mat_inverse, mat_mul};
use solidcraft_feature_contact::{Feature, Shape, Touch, TouchKey};
use solidcraft_geom::prelude::*;
use solidcraft_kernel::api::record::Vec3;

use super::FrameChecks;
use super::contact_sweep::{ContactGeometry, Spent};
use crate::params::bad;
use crate::schema::joints::{BudgetStop, ContactStop, HeldTouch, SlideReport};
use crate::{EngineError, Session};

/// The halvings that find where a held touch ran off its feature, between two positions checked.
pub(super) const END_STEPS: usize = 30;
/// Where a held touch runs off its feature this near the start of a drive (a fraction of it), it
/// has not got anywhere: the halvings that find the end stop a little past where it starts.
const AT_START: f64 = 1e-6;
/// How many times one step holds the touches it stops on and goes on.
const ROUNDS: usize = 3;
/// How far past its ends (mm on an edge, rad round an arc) a held point still counts as on it.
const SLACK: f64 = 1e-9;
/// How near (mm) the touches of two parts are to be at one place: where a feature runs on smoothly
/// into another there, either may be the one held. A step that ended where a held touch ran off its
/// feature leaves it short of the end by up to its travel over 2^[`END_STEPS`] (about 1e-9 mm on a
/// step of a few mm), and which piece of an outline gives a touch's nearest points there depends on
/// the last digits: the nearest points of the two features found can be that far apart.
const ONE_PLACE: f64 = 1e-6;
/// How far (mm, and in each entry of a turn) the parts may stand from where the trial had them.
const SAME_PLACE: f64 = 1e-6;
/// How many touch bands apart two parts that stopped a reach may be and still be held.
const NEAR_BANDS: f64 = 4.0;

const BROKEN: &str = "a held touch did not stay as it was held";

/// The error of a drive where a held touch came apart: the reach goes back to not sliding.
pub(super) fn broken() -> EngineError {
    bad("joint.reach", BROKEN)
}

/// How the held touches are at a position.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum State {
    /// Each at the distance held, its points on their features.
    On,
    /// At the distance held, but a point has run off the end of its feature.
    Off,
    /// One is not at the distance held.
    Broken,
}

/// A body of a contact geometry, by what names it in every geometry of the design
/// ([`ContactGeometry::body_name`]).
type BodyName = (Vec<u64>, usize);

/// An arc of an outline, in its body's frame: the directions from its centre it covers.
#[derive(Clone, Copy, Debug)]
struct Round {
    center: Vec3,
    x: Vec3,
    y: Vec3,
    start: f64,
    sweep: f64,
    radius: f64,
    convex: bool,
}

impl Round {
    fn of(f: &Feature) -> Option<Round> {
        let Shape::Arc { center, start, sweep, radius, convex } = f.shape else { return None };
        Some(Round { center: at(f, center.x, center.y), x: f.plane.x, y: f.plane.y, start, sweep, radius, convex })
    }

    /// Whether the arc covers direction `d` from its centre (in its plane). A convex arc is taken to
    /// run on past its ends by the turn whose sag is `ends` (mm): where a touch held on it runs that
    /// little way past an end, the piece the arc runs into there is no nearer than the arc's circle by
    /// more than that sag, so the parts are no nearer than held (a round running smoothly into a flat
    /// side, tilted a hair off the flat it rests on).
    fn covers(&self, d: Vec3, ends: f64) -> bool {
        if self.sweep.abs() >= TAU - SLACK {
            return true;
        }
        let slack = if self.convex && ends > 0.0 && self.radius > 0.0 { (2.0 * ends / self.radius).sqrt().max(SLACK) } else { SLACK };
        let angle = d.dot(self.y).det_atan2(d.dot(self.x));
        let along = if self.sweep >= 0.0 { (angle - self.start).rem_euclid(TAU) } else { (self.start - angle).rem_euclid(TAU) };
        along <= self.sweep.abs() + slack || along >= TAU - slack
    }
}

/// A point of an outline's plane, in its body's frame.
fn at(f: &Feature, u: f64, v: f64) -> Vec3 {
    f.plane.origin + f.plane.x * u + f.plane.y * v
}

/// What a held point keeps its distance from.
#[derive(Clone, Copy, Debug)]
enum Along {
    /// An edge: from `o` along `x` for `len`, the outside to `n`.
    Edge { o: Vec3, x: Vec3, n: Vec3, len: f64 },
    /// A round's axis (`z`, through its centre); `concave` for a hole's wall, the point inside it.
    Axis { z: Vec3, round: Round, concave: bool },
}

/// A touch held: the centre or corner of one part's feature (`by`) kept `distance` from the edge or
/// the axis of the other's (`on`).
#[derive(Clone, Debug)]
struct Hold {
    on: BodyName,
    by: BodyName,
    /// The bodies as the contact geometry pairs them, and which pieces of their outlines touch.
    pair: (BodyName, BodyName),
    key: TouchKey,
    along: Along,
    /// The centre or corner, in `by`'s frame, and its round (none for a corner).
    point: Vec3,
    round: Option<Round>,
    /// Held from where the hold starts on (NaN before).
    distance: f64,
    /// Its distance is to be taken again where the next drive starts.
    fresh: bool,
    /// How far (mm) past the ends of its features the touch still counts as on them: 0 but for the
    /// rounding (`SLACK`); the tolerance of its distance where a drive's end is checked, and through a
    /// drive that starts with the touch a hair past them.
    ends: f64,
    report: HeldTouch,
    /// A side held on an edge: the second place of `by` on the same edge ([`line`]).
    second: Option<Second>,
}

/// The second place of a side held on an edge: as [`Hold`] has its first.
#[derive(Clone, Debug)]
struct Second {
    point: Vec3,
    round: Option<Round>,
    key: TouchKey,
    distance: f64,
    report: HeldTouch,
}

impl Hold {
    /// From a touch of the bodies `pair` (its `a` on the first): `None` for touches that are not
    /// held (caps, an edge on an edge, a corner on a corner, a hole's wall on an edge).
    fn of(touch: &Touch, pair: (BodyName, BodyName), names: (&str, &str)) -> Option<Hold> {
        let (fa, fb) = (&touch.a, &touch.b);
        let concave = |f: &Feature| matches!(f.shape, Shape::Arc { convex: false, .. });
        // Which side has the edge or the axis.
        let a_on = match (fa.shape, fb.shape) {
            (Shape::Edge { .. }, Shape::Arc { convex: true, .. } | Shape::Corner { .. }) => true,
            (Shape::Arc { convex: true, .. } | Shape::Corner { .. }, Shape::Edge { .. }) => false,
            (Shape::Arc { .. }, Shape::Arc { .. }) if concave(fa) && concave(fb) => return None,
            (Shape::Arc { .. }, Shape::Arc { .. }) => !concave(fb),
            (Shape::Arc { .. }, Shape::Corner { .. }) => true,
            (Shape::Corner { .. }, Shape::Arc { .. }) => false,
            _ => return None,
        };
        let (on_f, by_f, on, by, on_name, by_name) = if a_on {
            (fa, fb, pair.0.clone(), pair.1.clone(), names.0, names.1)
        } else {
            (fb, fa, pair.1.clone(), pair.0.clone(), names.1, names.0)
        };
        let normal = on_f.plane.x.cross(on_f.plane.y);
        let (along, on_kind) = match on_f.shape {
            Shape::Edge { a, b } => {
                let d = (b - a).normalized()?;
                // The material is to the left of the edge, going from `a` to `b`.
                let n = on_f.plane.x * d.y - on_f.plane.y * d.x;
                let o = at(on_f, a.x, a.y);
                (Along::Edge { o, x: (at(on_f, b.x, b.y) - o).normalized()?, n, len: b.dist(a) }, "edge")
            }
            Shape::Arc { convex, .. } => {
                (Along::Axis { z: normal, round: Round::of(on_f)?, concave: !convex }, if convex { "arc" } else { "concave" })
            }
            _ => return None,
        };
        let (point, round, by_kind) = match by_f.shape {
            Shape::Arc { center, .. } => (at(by_f, center.x, center.y), Some(Round::of(by_f)?), "arc"),
            Shape::Corner { at: c, .. } => (at(by_f, c.x, c.y), None, "corner"),
            _ => return None,
        };
        // The distance is taken when the hold starts (`drive`).
        let report = HeldTouch { a: on_name.to_string(), b: by_name.to_string(), on: on_kind.into(), by: by_kind.into(), distance: f64::NAN };
        Some(Hold { on, by, pair, key: touch.key, along, point, round, distance: f64::NAN, fresh: false, ends: 0.0, report, second: None })
    }

    /// The distance of the point from the edge or the axis where `on` and `by` stand, and whether
    /// both points of the touch are on their features.
    fn measure(&self, on: &Mat, by: &Mat) -> Option<(f64, bool)> {
        let into_on = mat_mul(&mat_inverse(on)?, by);
        let (distance, on_it) = self.measure_at(&into_on, self.point, self.round.as_ref())?;
        match &self.second {
            Some(second) => Some((distance, on_it && self.measure_at(&into_on, second.point, second.round.as_ref())?.1)),
            None => Some((distance, on_it)),
        }
    }

    /// The distance of a side's second place from the edge (none for a touch at one place).
    fn second_distance(&self, on: &Mat, by: &Mat) -> Option<f64> {
        let second = self.second.as_ref()?;
        self.measure_at(&mat_mul(&mat_inverse(on)?, by), second.point, second.round.as_ref()).map(|m| m.0)
    }

    /// Takes the distances it holds where `on` and `by` stand.
    fn take_distances(&mut self, on: &Mat, by: &Mat) -> Option<()> {
        self.distance = self.measure(on, by)?.0;
        self.report.distance = self.distance;
        if self.second.is_some() {
            let d = self.second_distance(on, by)?;
            if let Some(second) = &mut self.second {
                (second.distance, second.report.distance) = (d, d);
            }
        }
        Some(())
    }

    /// [`Hold::measure`] of the centre or corner `point` (in `by`'s frame, its round `round`), `by`
    /// placed in `on`'s frame by `into_on`.
    fn measure_at(&self, into_on: &Mat, point: Vec3, round: Option<&Round>) -> Option<(f64, bool)> {
        let p = apply_point(into_on, point);
        // The way from the point to where it touches, in `on`'s frame.
        let (distance, on_it, toward) = match self.along {
            Along::Edge { o, x, n, len } => {
                let s = (p - o).dot(x);
                let slack = self.ends.max(SLACK);
                ((p - o).dot(n), (-slack..=len + slack).contains(&s), -n)
            }
            Along::Axis { z, round, concave } => {
                let r = p - round.center;
                let across = r - z * r.dot(z);
                let u = across.normalized()?;
                (across.len(), round.covers(u, self.ends), if concave { u } else { -u })
            }
        };
        let by_it = match round {
            Some(round) => round.covers(apply_vector(&mat_inverse(into_on)?, toward), self.ends),
            None => true,
        };
        Some((distance, on_it && by_it))
    }

    /// The trial joint that holds it, where `on` and `by` (world) place the two bodies in `doc`.
    fn joint(&self, doc: &Document, on: &Mat, by: &Mat, id: u64, name: String) -> Option<Joint> {
        let (on_occ, by_occ) = (*self.on.0.first()?, *self.by.0.first()?);
        let p = apply_point(by, self.point);
        // A frame on each side (world), and the values that put B's on A's.
        let (a_frame, b_frame, kind, values) = match self.along {
            Along::Edge { o, x, n, .. } => {
                let (o, x, n) = (apply_point(on, o), apply_vector(on, x), apply_vector(on, n));
                let y = n.cross(x);
                let r = p - o;
                // B's z against A's and its x along A's: the turn after the offset is none. A side on
                // the edge keeps its direction too: B's plane on A's, turning only about A's z (the
                // edge's normal), which the parts' own plane keeps as it is.
                let values = if self.second.is_some() { vec![r.dot(x), r.dot(y), 0.0] } else { vec![r.dot(x), r.dot(y), 0.0, 0.0, 0.0] };
                let kind = if self.second.is_some() { JointKind::Planar } else { JointKind::PointOnPlane };
                ((o, n, x), (p, -n, x), kind, values)
            }
            Along::Axis { z, round, .. } => {
                let (c, z, x) = (apply_point(on, round.center), apply_vector(on, z), apply_vector(on, round.x));
                let y = z.cross(x);
                let r = p - c;
                let around = r.dot(y).det_atan2(r.dot(x));
                let turned = x * around.det_cos() + y * around.det_sin();
                ((c, z, x), (p, -z, turned), JointKind::PointOnCylinder, vec![around, r.dot(z), 0.0, 0.0, 0.0])
            }
        };
        let origin = |occ: u64, (o, z, x): (Vec3, Vec3, Vec3)| -> Option<JointOrigin> {
            let local = mat_inverse(&joints::occurrence_world(doc, occ))?;
            let snap = Snap::Frame { origin: apply_point(&local, o), z: apply_vector(&local, z), x: Some(apply_vector(&local, x)) };
            Some(JointOrigin::new(occ, snap))
        };
        Some(Joint {
            id,
            name,
            kind,
            a: origin(on_occ, a_frame)?,
            b: origin(by_occ, b_frame)?,
            values,
            limits: Vec::new(),
            flip: false,
            offset: self.distance,
            offset_xy: [0.0, 0.0],
            angle: 0.0,
            suppressed: false,
            exprs: JointExprs::default(),
            captured: None,
            base_values: None,
            base_exprs: Vec::new(),
            starts_at: None,
            constraint: None,
            dynamics: Vec::new(),
        })
    }
}

/// The touches a drive holds ([`super::drive_holding`]).
pub(super) struct Holds {
    holds: Vec<Hold>,
    /// How far round a held touch the gaps between its parts leave it out (mm).
    around: f64,
    /// How far from the distance held a touch may be (mm).
    tol: f64,
    /// The bodies of each hold (`on`, `by`) in the geometry attached.
    bodies: RefCell<Vec<(usize, usize)>>,
    /// The last hold found off its feature.
    off: Cell<Option<usize>>,
}

impl Holds {
    /// Holds the touches in `geometry`'s gaps, and finds their bodies in it; false when one of them
    /// is not there.
    pub(super) fn attach(&self, geometry: &mut ContactGeometry) -> bool {
        let mut bodies = Vec::new();
        let mut held: Vec<((usize, usize), Vec<TouchKey>)> = Vec::new();
        for h in &self.holds {
            let found = |name: &BodyName| geometry.body_named(name);
            let (Some(on), Some(by), Some(first), Some(second)) = (found(&h.on), found(&h.by), found(&h.pair.0), found(&h.pair.1)) else {
                return false;
            };
            bodies.push((on, by));
            match held.iter_mut().find(|(p, _)| *p == (first, second)) {
                Some((_, keys)) => keys.extend(h.keys()),
                None => held.push(((first, second), h.keys().collect())),
            }
        }
        geometry.hold(held, self.around);
        *self.bodies.borrow_mut() = bodies;
        true
    }

    /// How the touches are where `frames` ([`ContactGeometry::frames`] of the geometry attached)
    /// places the bodies.
    pub(super) fn state(&self, frames: &[Mat]) -> State {
        let bodies = self.bodies.borrow();
        let mut state = State::On;
        for (i, (h, (on, by))) in self.holds.iter().zip(bodies.iter()).enumerate() {
            let Some((distance, on_it)) = frames.get(*on).zip(frames.get(*by)).and_then(|(a, b)| h.measure(a, b)) else {
                return State::Broken;
            };
            if !((distance - h.distance).abs() <= self.tol) {
                return State::Broken;
            }
            // A side on an edge: its second place at its distance too.
            if let Some(second) = &h.second
                && !frames
                    .get(*on)
                    .zip(frames.get(*by))
                    .and_then(|(a, b)| h.second_distance(a, b))
                    .is_some_and(|d| (d - second.distance).abs() <= self.tol)
            {
                return State::Broken;
            }
            if !on_it && state == State::On {
                state = State::Off;
                self.off.set(Some(i));
            }
        }
        state
    }
}

/// What a reach that slid did.
pub(crate) struct Slid {
    pub(crate) report: SlideReport,
    /// What stopped it: the contact it stopped on last, or the held touch whose feature ended;
    /// none when nothing did.
    pub(crate) stop: Option<ContactStop>,
    /// The design's joints it moved.
    pub(crate) moved: Vec<u64>,
    /// Where a contact check ran out of its budget: it stopped at the last position checked clear.
    pub(crate) budget: Option<BudgetStop>,
}

/// After a reach stopped on `stop` (where `s` stands): holds the touch and goes on toward `asked`
/// ([`self`]). `None`, and `s` as it was, when it can't: the reach stands as it stopped. `frame`: what
/// is left of the reach's `frame_checks`, which its drives take from.
pub(crate) fn slide(s: &mut Session, asked: &joints::Reach, stop: &ContactStop, frame: &FrameChecks) -> Option<Slid> {
    // A round that went back to the design placed it with the design's own solve, which also moves
    // the shown moves that follow the parts it moved (#25873): they go back with the design. Where
    // it slides, the rounds' solves compose those moves one after the other, as one solve from where
    // the step stopped to where it ends would.
    let start = (s.doc.clone(), s.pending_moves.clone(), s.exploded.clone(), s.pending_move_records.clone());
    let slid = slide_from(s, asked, stop, frame);
    if slid.is_none() {
        (s.doc, s.pending_moves, s.exploded, s.pending_move_records) = start;
    }
    slid
}

fn slide_from(s: &mut Session, asked: &joints::Reach, stop: &ContactStop, frame: &FrameChecks) -> Option<Slid> {
    let mut held: Vec<Hold> = Vec::new();
    // The touches the reply lists as held: each as it was when first held, while it is still held.
    let mut listed: Vec<Hold> = Vec::new();
    let mut report =
        SlideReport { held: Vec::new(), stopped_by_feature_end: None, nothing_left_free: None, stopped_by_held_loop: None, followed_curve: None };
    let mut stop = stop.clone();
    let mut last = Some(stop.clone());
    let mut moved = BTreeSet::new();
    let mut budget = None;
    let tried = Tried::default();
    for round in 0..ROUNDS {
        let geometry = ContactGeometry::new(s).ok()?;
        let frames = geometry.frames(s).ok()?;
        let band = geometry.touch_band();
        // Another contact of two parts already held: the places of theirs not held yet (none: it
        // stops there).
        let Some(groups) = touches_held(s, &geometry, &frames, &stop, band, &held) else {
            // The first touch can't be held: the reach stands as it stopped.
            if round == 0 {
                return no("the touch can't be held");
            }
            break;
        };
        // The touches held before are measured again where this round starts.
        for h in &mut held {
            h.fresh = true;
        }
        let here = Here { s: &*s, asked, geometry: &geometry, frames: &frames, band, frame, tried: &tried };
        // Places the others held already keep where they are along the way the reach asks are not
        // held too: a part lying flat on another, along it, is held at one of its places.
        let groups = here.implied_out(&held, groups);
        // Where two features of a part run on smoothly into each other at the touch, either may be the
        // one it goes on along: the first that gets anywhere. One gets nowhere where it runs off its
        // feature where the step starts, or where holding it can't be driven at all.
        let mut pick = vec![0; groups.len()];
        let (now, done) = loop {
            let mut now = held.clone();
            now.extend(groups.iter().zip(&pick).filter_map(|(g, k)| g.get(*k).cloned()));
            let done = here.drive(&mut now, false, None);
            let other = |g: &usize| pick.get(*g).is_some_and(|k| k + 1 < groups[*g].len());
            let nowhere = match &done {
                Some(Trial::Driven { feature_end: Some((at, off)), .. }) if *at <= AT_START => off.checked_sub(held.len()).filter(other),
                None => (0..groups.len()).find(other),
                _ => None,
            };
            if let Some(g) = nowhere {
                pick[g] += 1;
                continue;
            }
            // Every choice ends at the end of its features where it starts: a touch held a hair past
            // the end of its round, where that runs smoothly into a flat side (a part lying flat,
            // tilted a hair), taken as on it.
            if let Some(Trial::Driven { feature_end: Some((at, _)), .. }) = &done
                && *at <= AT_START
            {
                let mut again = now.clone();
                if let Some(seam @ Trial::Driven { .. }) = here.drive(&mut again, true, None)
                    && !matches!(&seam, Trial::Driven { feature_end: Some((at, _)), .. } if *at <= AT_START)
                {
                    break (again, Some(seam));
                }
            }
            break (now, done);
        };
        // Held all together, the touches leave nothing that moves toward the target, or stop it short:
        // one of them let go of, where that gets the point nearer.
        let (now, done) = match here.let_go(now, done) {
            (now, Some(done)) => (now, done),
            (_, None) => return None,
        };
        let Trial::Driven { t, stopped, feature_end, held_loop, budget: ran } = done else {
            report.nothing_left_free = Some([stop.a.clone(), stop.b.clone()]);
            break;
        };
        // The design's joints to where the trial had them; its own solve must place every part there.
        let doc = s.doc_mut();
        for j in &mut doc.assembly.joints {
            if let Some(tj) = t.doc.assembly.joints.iter().find(|x| x.id == j.id)
                && tj.values != j.values
            {
                j.values.clone_from(&tj.values);
                moved.insert(j.id);
            }
        }
        super::super::joints::place_grounded(s, &joints::Held::new());
        if !same_places(&super::positions(s), &super::positions(&t)) {
            return no("the design's own solve places the parts elsewhere");
        }
        // A touch let go of is no longer listed; a place held on its own before and now held with
        // another as a side is listed as the side.
        for h in now.iter().filter(|h| !held.iter().any(|x| x.same(h))) {
            listed.retain(|x| !x.same(h));
            listed.push(h.clone());
        }
        listed.retain(|h| now.iter().any(|x| x.same(h)));
        report.held = listed.iter().flat_map(Hold::reports).collect();
        held = now;
        if ran.is_some() {
            // Short of all else that would stop it: the next step goes on from here.
            (budget, last) = (ran, None);
            break;
        }
        match (stopped, feature_end) {
            (Some(next), _) => {
                stop = next.clone();
                last = Some(next);
            }
            (None, Some((fraction, off))) => {
                let h = held.get(off)?;
                report.stopped_by_feature_end = Some([h.report.a.clone(), h.report.b.clone()]);
                last = Some(ContactStop { a: h.report.a.clone(), b: h.report.b.clone(), fraction });
                break;
            }
            (None, None) => {
                // Short of the target where a loop through a held touch can't close: that touch
                // stops it.
                last = held_loop.and_then(|i| held.get(i)).map(|h| ContactStop { a: h.report.a.clone(), b: h.report.b.clone(), fraction: 1.0 });
                report.stopped_by_held_loop = last.as_ref().map(|c| [c.a.clone(), c.b.clone()]);
                break;
            }
        }
    }
    Some(Slid { report, stop: last, moved: moved.into_iter().collect(), budget })
}

/// The touches of the two parts `stop` names, where `s` stands, as holds: one list per place they
/// touch (more than one hold where a feature runs on smoothly into another there). `None` when
/// there is one that can't be held, or none.
fn touches_held(s: &Session, geometry: &ContactGeometry, frames: &[Mat], stop: &ContactStop, band: f64, held: &[Hold]) -> Option<Vec<Vec<Hold>>> {
    let mut groups: Vec<(Vec<(Vec3, Vec3)>, Vec<Hold>)> = Vec::new();
    let name = |i: usize| -> Option<(BodyName, String)> {
        let body = geometry.body_name(i)?;
        // Only parts placed in the design itself: the held joint is between two of its occurrences.
        let [occ] = body.0.as_slice() else { return None };
        let o = s.doc.occurrences.iter().find(|o| o.id == *occ)?;
        Some((body, o.name.clone()))
    };
    for pair in geometry.bodies_of(&stop.a, &stop.b) {
        // Two parts already held at one place: their other places within the bands a touch may be
        // held at (one place is held a little further off than where the drive stops at another).
        let again = held.iter().any(|h| h.pair == pair_names(geometry, pair).unwrap_or_default());
        let more = if again { NEAR_BANDS * band } else { 0.0 };
        let Some((gap, touches)) = geometry.touches_within(pair, frames, more) else { continue };
        if !(gap <= NEAR_BANDS * band) {
            continue;
        }
        let ((first, a), (second, b)) = (name(pair.0)?, name(pair.1)?);
        let from = groups.len();
        for touch in &touches {
            let hold = Hold::of(touch, (first.clone(), second.clone()), (&a, &b));
            // A place held already, or one that is not touching.
            if again && (touch.gap > NEAR_BANDS * band || hold.as_ref().is_some_and(|h| held.iter().any(|x| x.same(h)))) {
                continue;
            }
            // A straight piece on a straight piece touches where an end of one is: the corner there,
            // or the round it runs into, is a touch of its own, which is held.
            if hold.is_none() && matches!((touch.a.shape, touch.b.shape), (Shape::Edge { .. }, Shape::Edge { .. })) {
                continue;
            }
            let same = |at: &(Vec3, Vec3)| at.0.dist(touch.at.0) <= ONE_PLACE && at.1.dist(touch.at.1) <= ONE_PLACE;
            match groups.iter_mut().find(|(at, _)| at.iter().any(same)) {
                Some((at, holds)) => {
                    at.push(touch.at);
                    holds.extend(hold);
                }
                None => groups.push((vec![touch.at], hold.into_iter().collect())),
            }
        }
        // A part lying flat along a straight edge of the other touches it at two places of one side: where
        // the reach stops on it, a place found here and another on the same edge within the bands a touch
        // may be held at are held as the side. (A place met later, the part held already, is held as a
        // touch of its own, as before.)
        let partners: Vec<Hold> = if again {
            Vec::new()
        } else {
            let near = geometry.touches_within(pair, frames, NEAR_BANDS * band).map(|(_, near)| near).unwrap_or_default();
            near.iter().filter(|t| t.gap <= NEAR_BANDS * band).filter_map(|t| Hold::of(t, (first.clone(), second.clone()), (&a, &b))).collect()
        };
        let mut sides: Vec<Hold> = Vec::new();
        let mut k = from;
        while k < groups.len() {
            let Some((_, holds)) = groups.get_mut(k) else { break };
            // A place of a side found before.
            if holds.iter().any(|h| sides.iter().any(|l| l.same(h))) {
                groups.remove(k);
                continue;
            }
            let side = holds.iter().find_map(|h| partners.iter().find_map(|p| line(h, p)));
            if let Some(side) = side {
                sides.push(side.clone());
                *holds = vec![side];
            }
            k += 1;
        }
    }
    let groups: Vec<Vec<Hold>> = groups.into_iter().map(|(_, holds)| holds).collect();
    (!groups.is_empty() && groups.iter().all(|g| !g.is_empty())).then_some(groups)
}

impl Hold {
    /// Whether two holds are of one place of two parts: the same pieces of their outlines (a side on
    /// an edge is of both its places).
    fn same(&self, other: &Hold) -> bool {
        self.pair == other.pair && self.keys().any(|k| other.keys().any(|o| o == k))
    }

    /// The pieces of the outlines it holds: one place, or both of a side's.
    fn keys(&self) -> impl Iterator<Item = TouchKey> + '_ {
        std::iter::once(self.key).chain(self.second.as_ref().map(|s| s.key))
    }

    /// A side's two places, each held on its own (none for a touch at one place).
    fn places(&self) -> Vec<Hold> {
        let Some(second) = &self.second else { return Vec::new() };
        let first = Hold { second: None, ..self.clone() };
        let other = Hold {
            point: second.point,
            round: second.round,
            key: second.key,
            distance: second.distance,
            report: second.report.clone(),
            second: None,
            ..self.clone()
        };
        vec![first, other]
    }

    /// The touches a reply lists for it: a side on an edge as its two places.
    fn reports(&self) -> impl Iterator<Item = HeldTouch> + '_ {
        std::iter::once(self.report.clone()).chain(self.second.as_ref().map(|s| s.report.clone()))
    }
}

/// `first` and `other`, two places of one part held on one straight edge of the other, held as one: the
/// side between them kept on the edge at both their distances, free to slide along it. `None` where they
/// are not two places on one edge.
fn line(first: &Hold, other: &Hold) -> Option<Hold> {
    let (Along::Edge { o, x, n, .. }, Along::Edge { o: o2, x: x2, n: n2, .. }) = (first.along, other.along) else { return None };
    let one_edge = o.dist(o2) <= SLACK && x.dist(x2) <= SLACK && n.dist(n2) <= SLACK;
    let two_places = first.point.dist(other.point) > ONE_PLACE;
    (first.second.is_none()
        && other.second.is_none()
        && first.pair == other.pair
        && first.on == other.on
        && first.by == other.by
        && one_edge
        && two_places)
        .then(|| {
            let second = Second { point: other.point, round: other.round, key: other.key, distance: f64::NAN, report: other.report.clone() };
            Hold { second: Some(second), ..first.clone() }
        })
}

/// The names of the bodies `pair` of `geometry`, as a hold has them.
fn pair_names(geometry: &ContactGeometry, pair: (usize, usize)) -> Option<(BodyName, BodyName)> {
    Some((geometry.body_name(pair.0)?, geometry.body_name(pair.1)?))
}

/// What a step has tried on its trial copies, each by the design of the copy (to the last bit, the
/// touches it holds placed in it as joints): the reach on it, and how each drive of it ended. A trial
/// tried again gives what it gave, and is not worked out again: the rank test of a place reaches with
/// the holds the drive before it held, often from where that drive stopped at once, and a let-go
/// trial that keeps them drives as that one did.
#[derive(Default)]
struct Tried(RefCell<Vec<Tryout>>);

/// A trial copy tried ([`Tried`]).
struct Tryout {
    design: Arc<Document>,
    reached: Result<joints::Reached, String>,
    /// Each drive of it: what it held ([`Holding`]), and how far the point ended from the
    /// target (`None`: it got nowhere, or could not be driven).
    driven: Vec<(Holding, Option<f64>)>,
}

/// What a drive holds beyond its trial design: each touch (its pair and pieces, and how far past the
/// ends of its features it counts as on them), and the touch band.
type Holding = (Vec<((BodyName, BodyName), TouchKey, f64)>, f64);

impl Tried {
    /// The reach `asked` on the trial `t`: as worked out before on the same design, else worked out
    /// and kept.
    fn reach(&self, t: &Session, asked: &joints::Reach) -> Result<joints::Reached, String> {
        if let Some(x) = self.0.borrow().iter().find(|x| *x.design == *t.doc) {
            return x.reached.clone();
        }
        let reached = joints::reach(&t.doc, &t.model.state(), asked);
        self.0.borrow_mut().push(Tryout { design: t.doc.clone(), reached: reached.clone(), driven: Vec::new() });
        reached
    }

    /// How a drive of the design `design` holding `holding` ended before: `None` where there was none;
    /// `Some(None)` where it got nowhere.
    fn driven(&self, design: &Document, holding: &Holding) -> Option<Option<f64>> {
        let tried = self.0.borrow();
        let x = tried.iter().find(|x| *x.design == *design)?;
        x.driven.iter().find(|(h, _)| h == holding).map(|(_, miss)| *miss)
    }

    /// Keeps how a drive of the design `design` holding `holding` ended (after [`Tried::reach`] on it).
    fn drove(&self, design: &Document, holding: Holding, miss: Option<f64>) {
        if let Some(x) = self.0.borrow_mut().iter_mut().find(|x| *x.design == *design) {
            x.driven.push((holding, miss));
        }
    }
}

/// A round of a step, where it starts: what it tries its holds on.
struct Here<'a> {
    s: &'a Session,
    asked: &'a joints::Reach,
    geometry: &'a ContactGeometry,
    frames: &'a [Mat],
    band: f64,
    /// What is left of the reach's `frame_checks`, which its drives take from.
    frame: &'a FrameChecks,
    tried: &'a Tried,
}

impl Here<'_> {
    /// `groups` (of [`touches_held`]) less those whose place the others keep: in turn, the reach on a
    /// trial holding `held` and the groups kept so far (the first hold of each), and where it ends,
    /// how far the group's first hold has moved from its distance. No further than a held touch may
    /// be from its distance: kept by the others along the way the reach asks (the rank of the holds,
    /// along that way), and not held. A group the reach can't be tried for is kept.
    fn implied_out(&self, held: &[Hold], groups: Vec<Vec<Hold>>) -> Vec<Vec<Hold>> {
        if groups.len() + held.len() < 2 {
            return groups;
        }
        let tol = (0.25 * self.band).max(1e-6);
        let mut kept: Vec<Vec<Hold>> = Vec::new();
        for g in groups {
            let Some(first) = g.first() else { continue };
            if held.is_empty() && kept.is_empty() {
                kept.push(g);
                continue;
            }
            let mut with: Vec<Hold> = held.to_vec();
            with.extend(kept.iter().filter_map(|k| k.first().cloned()));
            if self.moved_by(&mut with, first).is_some_and(|m| m.abs() <= tol) {
                continue;
            }
            kept.push(g);
        }
        kept
    }

    /// How far the distance of `touch` changes where the reach on a trial holding `holds` ends;
    /// `None` where that can't be told.
    fn moved_by(&self, holds: &mut [Hold], touch: &Hold) -> Option<f64> {
        let (geometry, frames) = (self.geometry, self.frames);
        let mut t = self.s.scratch();
        for (k, h) in holds.iter_mut().enumerate() {
            let (on, by) = (frames.get(geometry.body_named(&h.on)?)?, frames.get(geometry.body_named(&h.by)?)?);
            let mut h = h.clone();
            if h.distance.is_nan() || h.fresh {
                h.take_distances(on, by)?;
            }
            let id = t.doc_mut().allocate_id().ok()?;
            let joint = h.joint(&t.doc, on, by, id, format!("Touch {}", k + 1))?;
            t.doc_mut().assembly.joints.push(joint);
        }
        super::super::joints::place_grounded(&mut t, &joints::Held::new());
        let reached = self.tried.reach(&t, self.asked).ok()?;
        if reached.values.is_empty() {
            return None;
        }
        let doc = t.doc_mut();
        for (id, q) in &reached.values {
            if let Some(j) = doc.assembly.joints.iter_mut().find(|j| j.id == *id) {
                j.values.clone_from(q);
            }
        }
        super::super::joints::place_grounded(&mut t, &joints::Held::new());
        let there = geometry.frames(&t).ok()?;
        let at = |f: &[Mat]| -> Option<f64> {
            touch.measure(f.get(geometry.body_named(&touch.on)?)?, f.get(geometry.body_named(&touch.by)?)?).map(|m| m.0)
        };
        Some(at(&there)? - at(frames)?)
    }

    /// A touch only pushes. Where `holds` held all together leave nothing that moves toward the
    /// target (`done` none or [`Trial::NothingFree`]), or the reach on the trial stops short on their
    /// loops, each of two or more is let go of in turn and the rest driven: the trial that ends with
    /// the point nearest the target, nearer than with all of them, is kept, with the holds it kept.
    /// Else `holds` and `done` as they were. The touch let go of is no longer left out of the contact
    /// checks of the drive: where its two parts meet again there, the drive stops. Where nothing is
    /// left free, a side held on an edge is let go of at either of its places too, the other held.
    fn let_go(&self, holds: Vec<Hold>, done: Option<Trial>) -> (Vec<Hold>, Option<Trial>) {
        let nothing = matches!(&done, None | Some(Trial::NothingFree));
        let short = match &done {
            None | Some(Trial::NothingFree) => true,
            Some(Trial::Driven { held_loop, .. }) => held_loop.is_some(),
        };
        let sides = if nothing { holds.iter().filter(|h| h.second.is_some()).count() } else { 0 };
        if !short || holds.len() + sides < 2 {
            return (holds, done);
        }
        let base = match &done {
            Some(Trial::Driven { t, .. }) => miss(t, self.asked),
            _ => miss(self.s, self.asked),
        };
        let Some(base) = base else { return (holds, done) };
        let beat = base - joints::REACH_TOL;
        let mut best: Option<(f64, Vec<Hold>, Trial)> = None;
        let mut tries: Vec<Vec<Hold>> = Vec::new();
        for k in (0..holds.len()).filter(|_| holds.len() >= 2) {
            let mut fewer = holds.clone();
            fewer.remove(k);
            tries.push(fewer);
        }
        for (k, h) in holds.iter().enumerate().filter(|(_, h)| nothing && h.second.is_some()) {
            for place in h.places() {
                let mut fewer = holds.clone();
                if let Some(slot) = fewer.get_mut(k) {
                    *slot = place;
                }
                tries.push(fewer);
            }
        }
        for mut fewer in tries {
            let Some(trial @ Trial::Driven { .. }) = self.drive(&mut fewer, false, Some(beat)) else { continue };
            let Trial::Driven { t, .. } = &trial else { continue };
            let Some(m) = miss(t, self.asked) else { continue };
            if m < beat && best.as_ref().is_none_or(|b| m < b.0) {
                best = Some((m, fewer, trial));
            }
        }
        match best {
            Some((_, fewer, trial)) => (fewer, Some(trial)),
            None => (holds, done),
        }
    }
}

/// How far the point `asked` takes is from its target where `s` stands.
fn miss(s: &Session, asked: &joints::Reach) -> Option<f64> {
    let world = if asked.path.is_empty() { joints::occurrence_world(&s.doc, asked.occurrence) } else { s.doc.path_placement(&asked.path)?.1 };
    Some(apply_point(&world, asked.point).dist(asked.to))
}

/// A step tried on the trial copy.
enum Trial {
    /// The touches held leave nothing that moves toward the target.
    NothingFree,
    /// Driven: the trial session where it ended, the contact that stopped it, and where a held
    /// touch ran off its feature (the fraction, and which hold).
    /// `held_loop`: the hold whose loop the reach on the trial stopped on short of the target.
    /// `budget`: where a contact check ran out of its budget, short of the rest.
    Driven { t: Box<Session>, stopped: Option<ContactStop>, feature_end: Option<(f64, usize)>, held_loop: Option<usize>, budget: Option<BudgetStop> },
}

impl Here<'_> {
    /// Drives the reach on a copy of the round's design with `holds` held as joints (their distances
    /// taken where the round starts). `None` when it can't be driven as held. With `seam`, a touch
    /// that starts a hair past the end of its features (no further than the sag of the tolerance) is
    /// taken as on them for the drive; one that starts on them, as it is. With `beat`, `None` too
    /// where the same trial was driven before in the step and ended no nearer the target than that
    /// (driven again, it would end there again).
    fn drive(&self, holds: &mut [Hold], seam: bool, beat: Option<f64>) -> Option<Trial> {
        let (geometry, frames, band) = (self.geometry, self.frames, self.band);
        let mut t = self.s.scratch();
        let mut ids = Vec::new();
        for (k, h) in holds.iter_mut().enumerate() {
            let (on, by) = (frames.get(geometry.body_named(&h.on)?)?, frames.get(geometry.body_named(&h.by)?)?);
            h.ends = 0.0;
            if seam && !h.measure(on, by)?.1 {
                h.ends = (0.25 * band).max(1e-6);
            }
            // Each round takes the distance of every touch it holds where it starts: a touch held
            // earlier in the step was kept within the tolerance of its distance, which a second touch
            // held with it has to agree with exactly (where a corner straight below a pivot is held,
            // the distance changes with the square of the turn, and the tolerance with it would be a
            // turn of degrees).
            if h.distance.is_nan() || h.fresh {
                h.take_distances(on, by)?;
                h.fresh = false;
            }
            let id = t.doc_mut().allocate_id().ok()?;
            ids.push(id);
            let joint = h.joint(&t.doc, on, by, id, format!("Touch {}", k + 1))?;
            t.doc_mut().assembly.joints.push(joint);
        }
        // The trial solved where it stands moves nothing.
        let before = super::positions(&t);
        super::super::joints::place_grounded(&mut t, &joints::Held::new());
        if !same_places(&before, &super::positions(&t)) {
            return no("the trial's solve moves the parts where they stand");
        }
        let design = t.doc.clone();
        let holding: Holding = (holds.iter().map(|h| (h.pair.clone(), h.key, h.ends)).collect(), band);
        // A drive takes from what is left of the frame's checks: one not driven again would leave the
        // next more of them.
        if let Some(beat) = beat
            && self.frame.get().is_none()
            && self.tried.driven(&design, &holding).is_some_and(|m| m.is_none_or(|m| m >= beat))
        {
            return None;
        }
        let done = self.drive_trial(t, holds, &ids);
        let end = match &done {
            Some(Trial::Driven { t, .. }) => miss(t, self.asked),
            _ => None,
        };
        self.tried.drove(&design, holding, end);
        done
    }

    /// [`Here::drive`] on the trial `t`, which holds `holds` as the joints `ids`.
    fn drive_trial(&self, mut t: Session, holds: &[Hold], ids: &[u64]) -> Option<Trial> {
        let reached = self.tried.reach(&t, self.asked);
        let still = |r: &joints::Reached| {
            r.values.iter().all(|(id, q)| {
                t.doc.assembly.joints.iter().find(|j| j.id == *id).is_some_and(|j| j.values.iter().zip(q).all(|(a, b)| (a - b).abs() <= SLACK))
            })
        };
        let want: Vec<(u64, Vec<f64>)> = match &reached {
            Ok(r) if !r.values.is_empty() && !still(r) => r.values.iter().map(|(id, q)| (*id, q.clone())).collect(),
            _ => return Some(Trial::NothingFree),
        };
        // A loop that stopped the reach short: a held touch's (by its joint), or, closing through the
        // holds, the last held.
        let held_loop = reached
            .as_ref()
            .ok()
            .and_then(|r| r.stopped_by_loop)
            .map(|id| ids.iter().position(|j| *j == id).unwrap_or(holds.len().saturating_sub(1)));
        let tol = (0.25 * self.band).max(1e-6);
        // Wide enough for the pieces next to a held one, narrow enough for another touch of the two.
        let around = (1e3 * self.band).min(0.1);
        let holds_of = |holds: Vec<Hold>| Holds { holds, around, tol, bodies: RefCell::default(), off: Cell::default() };
        let driven = holds_of(holds.to_vec());
        // Past a contact check's budget, to the last position checked clear.
        let (out, _) = match super::drive_holding(&mut t, &want, &BTreeSet::new(), true, Some(&driven), self.frame) {
            Ok(done) => done,
            Err(e) => return no(&format!("the drive: {e}")),
        };
        let off = driven.off.get();
        // Where it ended: nothing passes into anything, and the touches are as held, the ends of their
        // features taken on by the tolerance (a touch held where a round runs smoothly into a flat
        // side may end a hair past the round's end, no nearer than held).
        let ended = holds_of(holds.iter().cloned().map(|h| Hold { ends: tol, ..h }).collect());
        let mut check = ContactGeometry::new(&t).ok()?;
        if !check.overlaps(&t, &mut Spent::default(), true).ok()?.is_empty()
            || !ended.attach(&mut check)
            || ended.state(&check.frames(&t).ok()?) != State::On
        {
            return no("where it ended, parts pass into each other or a touch is not as held");
        }
        let stopped =
            out.get("stopped_by_contact").filter(|v| v.is_object()).map(|v| serde_json::from_value::<ContactStop>(v.clone())).transpose().ok()?;
        let feature_end = match out.get("stopped_by_feature_end").and_then(|v| v["fraction"].as_f64()) {
            Some(fraction) => Some((fraction, off?)),
            None => None,
        };
        let budget =
            out.get("stopped_by_budget").filter(|v| v.is_object()).map(|v| serde_json::from_value::<BudgetStop>(v.clone())).transpose().ok()?;
        Some(Trial::Driven { t: Box::new(t), stopped, feature_end, held_loop, budget })
    }
}

/// A touch a reach that followed a contact curve held, as a slide reports it: `touch` of the bodies
/// `pair` (as [`ContactGeometry::body_name`] names them, `touch.a` on the first), measured where
/// `frames` of `geometry` has them. `None` for a touch a slide does not hold.
pub(super) fn held_touch(s: &Session, geometry: &ContactGeometry, frames: &[Mat], touch: &Touch, pair: (BodyName, BodyName)) -> Option<HeldTouch> {
    let name = |b: &BodyName| -> Option<String> {
        let [occ] = b.0.as_slice() else { return None };
        s.doc.occurrences.iter().find(|o| o.id == *occ).map(|o| o.name.clone())
    };
    let (a, b) = (name(&pair.0)?, name(&pair.1)?);
    let h = Hold::of(touch, pair, (&a, &b))?;
    let (on, by) = (frames.get(geometry.body_named(&h.on)?)?, frames.get(geometry.body_named(&h.by)?)?);
    let distance = h.measure(on, by)?.0;
    let mut report = h.report;
    report.distance = distance;
    Some(report)
}

/// Gives up on sliding (`None`); a test run says why.
fn no<T>(why: &str) -> Option<T> {
    #[cfg(test)]
    println!("slide: no: {why}");
    let _ = why;
    None
}

/// Whether two lists of [`super::positions`] of one design place everything alike.
pub(super) fn same_places(a: &[(String, Mat)], b: &[(String, Mat)]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|((x, m), (y, n))| x == y && m.iter().flatten().zip(n.iter().flatten()).all(|(p, q)| (p - q).abs() <= SAME_PLACE))
}
