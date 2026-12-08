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
use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::f64::consts::TAU;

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
}

impl Round {
    fn of(f: &Feature) -> Option<Round> {
        let Shape::Arc { center, start, sweep, .. } = f.shape else { return None };
        Some(Round { center: at(f, center.x, center.y), x: f.plane.x, y: f.plane.y, start, sweep })
    }

    /// Whether the arc covers direction `d` from its centre (in its plane).
    fn covers(&self, d: Vec3) -> bool {
        if self.sweep.abs() >= TAU - SLACK {
            return true;
        }
        let angle = d.dot(self.y).det_atan2(d.dot(self.x));
        let along = if self.sweep >= 0.0 { (angle - self.start).rem_euclid(TAU) } else { (self.start - angle).rem_euclid(TAU) };
        along <= self.sweep.abs() + SLACK || along >= TAU - SLACK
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
        Some(Hold { on, by, pair, key: touch.key, along, point, round, distance: f64::NAN, report })
    }

    /// The distance of the point from the edge or the axis where `on` and `by` stand, and whether
    /// both points of the touch are on their features.
    fn measure(&self, on: &Mat, by: &Mat) -> Option<(f64, bool)> {
        let into_on = mat_mul(&mat_inverse(on)?, by);
        let p = apply_point(&into_on, self.point);
        // The way from the point to where it touches, in `on`'s frame.
        let (distance, on_it, toward) = match self.along {
            Along::Edge { o, x, n, len } => {
                let s = (p - o).dot(x);
                ((p - o).dot(n), (-SLACK..=len + SLACK).contains(&s), -n)
            }
            Along::Axis { z, round, concave } => {
                let r = p - round.center;
                let across = r - z * r.dot(z);
                let u = across.normalized()?;
                (across.len(), round.covers(u), if concave { u } else { -u })
            }
        };
        let by_it = match &self.round {
            Some(round) => round.covers(apply_vector(&mat_inverse(&into_on)?, toward)),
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
                // B's z against A's and its x along A's: the turn after the offset is none.
                ((o, n, x), (p, -n, x), JointKind::PointOnPlane, vec![r.dot(x), r.dot(y), 0.0, 0.0, 0.0])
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
                Some((_, keys)) => keys.push(h.key),
                None => held.push(((first, second), vec![h.key])),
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
    let mut report =
        SlideReport { held: Vec::new(), stopped_by_feature_end: None, nothing_left_free: None, stopped_by_held_loop: None, followed_curve: None };
    let mut stop = stop.clone();
    let mut last = Some(stop.clone());
    let mut moved = BTreeSet::new();
    let mut budget = None;
    for round in 0..ROUNDS {
        // Another contact of two parts already held: it stops there.
        if held.iter().any(|h| (h.report.a == stop.a && h.report.b == stop.b) || (h.report.a == stop.b && h.report.b == stop.a)) {
            break;
        }
        let geometry = ContactGeometry::new(s).ok()?;
        let frames = geometry.frames(s).ok()?;
        let band = geometry.touch_band();
        let Some(groups) = touches_held(s, &geometry, &frames, &stop, band) else {
            // The first touch can't be held: the reach stands as it stopped.
            if round == 0 {
                return no("the touch can't be held");
            }
            break;
        };
        // Where two features of a part run on smoothly into each other at the touch, either may be the
        // one it goes on along: the first that gets anywhere. One gets nowhere where it runs off its
        // feature where the step starts, or where holding it can't be driven at all.
        let mut pick = vec![0; groups.len()];
        let (now, done) = loop {
            let mut now = held.clone();
            now.extend(groups.iter().zip(&pick).filter_map(|(g, k)| g.get(*k).cloned()));
            let done = drive(s, asked, &mut now, &geometry, &frames, band, frame);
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
            break (now, done?);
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
        report.held.extend(now[held.len()..].iter().map(|h| h.report.clone()));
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
fn touches_held(s: &Session, geometry: &ContactGeometry, frames: &[Mat], stop: &ContactStop, band: f64) -> Option<Vec<Vec<Hold>>> {
    let mut groups: Vec<(Vec<(Vec3, Vec3)>, Vec<Hold>)> = Vec::new();
    let name = |i: usize| -> Option<(BodyName, String)> {
        let body = geometry.body_name(i)?;
        // Only parts placed in the design itself: the held joint is between two of its occurrences.
        let [occ] = body.0.as_slice() else { return None };
        let o = s.doc.occurrences.iter().find(|o| o.id == *occ)?;
        Some((body, o.name.clone()))
    };
    for pair in geometry.bodies_of(&stop.a, &stop.b) {
        let Some((gap, touches)) = geometry.touches(pair, frames) else { continue };
        if !(gap <= NEAR_BANDS * band) {
            continue;
        }
        let ((first, a), (second, b)) = (name(pair.0)?, name(pair.1)?);
        for touch in &touches {
            let hold = Hold::of(touch, (first.clone(), second.clone()), (&a, &b));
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
    }
    let groups: Vec<Vec<Hold>> = groups.into_iter().map(|(_, holds)| holds).collect();
    (!groups.is_empty() && groups.iter().all(|g| !g.is_empty())).then_some(groups)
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

/// Drives the reach on a copy of `s` with `holds` held as joints (their distances taken where
/// `frames` of `geometry` has them). `None` when it can't be driven as held. `frame`: what is left of
/// the reach's `frame_checks`.
fn drive(
    s: &Session,
    asked: &joints::Reach,
    holds: &mut [Hold],
    geometry: &ContactGeometry,
    frames: &[Mat],
    band: f64,
    frame: &FrameChecks,
) -> Option<Trial> {
    let mut t = s.scratch();
    let mut ids = Vec::new();
    for (k, h) in holds.iter_mut().enumerate() {
        let (on, by) = (frames.get(geometry.body_named(&h.on)?)?, frames.get(geometry.body_named(&h.by)?)?);
        // A touch held earlier in the step keeps the distance it was held at.
        if h.distance.is_nan() {
            h.distance = h.measure(on, by)?.0;
            h.report.distance = h.distance;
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
    let reached = joints::reach(&t.doc, &t.model.state(), asked);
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
    let held_loop =
        reached.as_ref().ok().and_then(|r| r.stopped_by_loop).map(|id| ids.iter().position(|j| *j == id).unwrap_or(holds.len().saturating_sub(1)));
    let holds = Holds {
        holds: holds.to_vec(),
        // Wide enough for the pieces next to a held one, narrow enough for another touch of the two.
        around: (1e3 * band).min(0.1),
        tol: (0.25 * band).max(1e-6),
        bodies: RefCell::default(),
        off: Cell::default(),
    };
    // Past a contact check's budget, to the last position checked clear.
    let (out, _) = match super::drive_holding(&mut t, &want, &BTreeSet::new(), true, Some(&holds), frame) {
        Ok(done) => done,
        Err(e) => return no(&format!("the drive: {e}")),
    };
    let off = holds.off.get();
    // Where it ended: nothing passes into anything, and the touches are as held.
    let mut check = ContactGeometry::new(&t).ok()?;
    if !check.overlaps(&t, &mut Spent::default(), true).ok()?.is_empty()
        || !holds.attach(&mut check)
        || holds.state(&check.frames(&t).ok()?) != State::On
    {
        return no("where it ended, parts pass into each other or a touch is not as held");
    }
    let stopped =
        out.get("stopped_by_contact").filter(|v| v.is_object()).map(|v| serde_json::from_value::<ContactStop>(v.clone())).transpose().ok()?;
    let feature_end = match out.get("stopped_by_feature_end").and_then(|v| v["fraction"].as_f64()) {
        Some(fraction) => Some((fraction, off?)),
        None => None,
    };
    let budget = out.get("stopped_by_budget").filter(|v| v.is_object()).map(|v| serde_json::from_value::<BudgetStop>(v.clone())).transpose().ok()?;
    Some(Trial::Driven { t: Box::new(t), stopped, feature_end, held_loop, budget })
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
