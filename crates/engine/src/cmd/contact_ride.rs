//! Following a stored contact curve (P4, stage 2). Once a `joint.reach` with `slide` on has ended
//! held on a touch of two flat parts that two joint values move ([`contact_curves`]), the next steps
//! go along that touch's curve instead of driving into the touch and holding it
//! ([`contact_slide`]). A step that rides takes the plain reach's values (where the reach goes with
//! no touch): where they move the two apart to the clear side, it leaves the curve and is today's
//! step. Else the reach is solved on the curve. Where one of the two values moves the point: the
//! plain reach's value of it, the curve followed to there (across smooth knots onto the next piece, at
//! a corner decided by the piece beyond; stopped at a corner, a fold, a limit, or a second touch of a
//! pair one of the two values moves). Where both do and no other free value moves it: the place along
//! the curve nearest the target, searched from where it stands (the touch leaves the two one degree of
//! freedom: [`nearest`]), with the same knots, limits and second touches (a fold holds nothing there,
//! neither value being held); where another free value moves it too, today's slide. Then the place
//! settled onto the touch exactly, the way checked against the other pairs of the contact sets, and the end checked as a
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
use solidcraft_doc::joints;
use solidcraft_doc::{Document, Mat, ModelState, apply_point};
use solidcraft_geom::prelude::*;

use super::contact_curves::{
    Advanced, Clip, Coord, Curve, Dir, End, Extended, Fix, Ground, Kind, NoSettle, Rig, Slope, TARGET_BANDS, Uncovered, Watched, Where, fingerprint,
    free_values, limits_of, state_of,
};
use solidcraft_kernel::api::record::Vec3;

use super::contact_sweep::{ContactGeometry, Spent};
use crate::Session;
use crate::schema::joints::{ContactStop, HeldTouch, SlideReport};

/// How far a plain reach may move the two to the clear side (touch bands, the gap's first-order change)
/// and still be followed along the curve: further, it leaves the curve.
const LEAVE_BANDS: f64 = 0.1;
/// Most pieces of a curve one step goes along.
const PIECES: usize = 8;
/// Most advances per piece of a step where one value moves the point, and most times a step builds on
/// where the curve ends.
const ROUNDS: usize = 4;
const BUILDS: usize = 32;
/// Where both values move the point: the first look along the curve (scaled mm, as [`Curve::walk`]
/// measures it) that says which way the miss falls; the widening of a bracket; how near (mm of the
/// point's travel, and at most scaled mm along the curve) the least miss is narrowed to; and the most
/// look-ups one piece's search makes.
const PROBE: f64 = 1e-4;
const WIDEN: f64 = std::f64::consts::GOLDEN_RATIO;
const NEAREST: f64 = 1e-7;
const NEAREST_ALONG: f64 = 1e-6;
const LOOKS: usize = 200;
/// Most an angle of the two changes between two places the other pairs are checked at (rad): a point
/// then goes no more than [`ARC`] times as far as between them.
const STRETCH: f64 = 0.05;
const ARC: f64 = 1.02;
/// How far ahead of where a step ends the curve is built (scaled mm), and the most nodes a step
/// builds; and how many nodes it is built each way when a drag first joins it.
const AHEAD: f64 = 2.0;
const BUILD: usize = 8;
const JOIN_NODES: usize = 4;
/// Most placements one `joint.reach` makes building curves ([`Budget`]): a placement of a design of
/// a few joints takes some 0.05 ms, a node of a curve some 20 to 60 placements.
#[cfg_attr(test, allow(dead_code))]
const BUILD_PLACEMENTS: usize = 120;
/// How near (scaled mm) where a drive stopped is to a curve to join it.
const JOIN_NEAR: f64 = 1e-3;
/// How far (rad or mm) a value is moved to see whether it moves the point a reach takes.
const NUDGE: f64 = 1e-4;
/// The cosine of the turn between two pieces at a knot past which a step goes on: a sharper turn is a
/// corner (a second place of the two parts takes over), where nothing is left free.
const SMOOTH: f64 = 0.9999;
/// How near (rad or mm) a value is to what a step left for the next to go on from it.
const SAME_VALUE: f64 = 1e-12;
/// Most placements a check of the way against a second touch makes.
const SCAN_PLACEMENTS: usize = 400;
/// Halvings that find a second touch along the way.
const SCAN_STEPS: usize = 40;
/// How far (mm) two bodies may move against each other on a stretch and still be taken as not moved:
/// a thousandth of the touch band of a part a millimetre across, far above the rounding of a placement.
const STILL: f64 = 1e-9;
/// Where both values move the point: a step short of the target that takes the point less than this
/// part of the pointer's move since the last step along that move (standing still, creeping, or
/// going back) has been left behind by it, and goes with the pointer instead where that takes the
/// point further along the move by at least [`FOLLOWS`] of it.
const KEEPS: f64 = 0.25;
const FOLLOWS: f64 = 0.25;
/// A pointer's move that takes it nearer the point than it was by more than this part of the move
/// comes back towards the point: the step does not follow that move.
const TOWARDS: f64 = 0.5;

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
    /// The store's entry of the curve ([`super::contact_curves::Entry::id`]: a pair may have more than one).
    entry: u64,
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
    /// The contact geometry of the whole design, the other pairs of it, and the free values of the
    /// design they were told for.
    geometry: ContactGeometry,
    watches: Vec<Watch>,
    candidates: Vec<Coord>,
    /// Which of the two values move the point of an occurrence (by its path), and where both do,
    /// whether another free value of the design moves it too.
    grab: Option<(u64, Vec<u64>, [bool; 2], bool)>,
    /// The point (in its part) and the target of the last step that rode: how far the pointer moved
    /// since.
    last: Option<(Vec3, Vec3)>,
}

/// What a step that followed a curve did.
pub(crate) struct Rode {
    pub(crate) report: SlideReport,
    pub(crate) stop: Option<ContactStop>,
    pub(crate) moved: Vec<u64>,
    /// The touch ended at a knot (the move is to the clear side of the piece beyond): today's drive
    /// takes the rest of the step from where the ride left it.
    pub(crate) left: bool,
    /// The two values alone move the point (no other free value of the design does): no joint goes
    /// on toward it past the stop.
    pub(crate) alone: bool,
}

/// The placements one `joint.reach` has left for building curves, from [`BUILD_PLACEMENTS`]: a step
/// that needs more of a curve than is built and left gives the step to today's slide, and the next
/// steps build on.
pub(crate) struct Budget(usize);

impl Budget {
    pub(crate) fn new() -> Budget {
        #[cfg(test)]
        let most = counts::BUDGET.with(std::cell::Cell::get).unwrap_or(usize::MAX);
        #[cfg(not(test))]
        let most = BUILD_PLACEMENTS;
        Budget(most)
    }

    pub(crate) fn spent(&self) -> bool {
        self.0 == 0
    }
}

/// The curve built `dir` by up to `nodes` nodes, within what is left of `budget`; `None` where nothing
/// is left.
fn build(curve: &mut Curve, rig: &mut Rig, limits: &[Option<(f64, f64)>; 2], dir: Dir, nodes: usize, budget: &mut Budget) -> Option<Extended> {
    if budget.spent() {
        return None;
    }
    let built = curve.extend_by(rig, limits, dir, nodes, budget.0);
    budget.0 = budget.0.saturating_sub(built.placements);
    Some(built)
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
        /// A reach's building budget for this test's thread: none unless a test sets one (the tests
        /// are of where a ride goes; what it costs is benched on a real design, against
        /// [`super::BUILD_PLACEMENTS`]).
        pub(crate) static BUDGET: Cell<Option<usize>> = const { Cell::new(None) };
        /// Every other pair classed as moved by nothing, as a class taken at a pose where nothing
        /// moves them would have it.
        pub(crate) static NEVER: Cell<bool> = const { Cell::new(false) };
        /// Steps a ride took to their end and found parts passing into each other there.
        static PASSED: Cell<usize> = const { Cell::new(0) };
        /// Positions drives checked for contact.
        static CHECKED: Cell<usize> = const { Cell::new(0) };
        /// The most positions one drive may check for this test's thread: what the budgets allow
        /// unless a test sets fewer.
        static CHECKS: Cell<Option<usize>> = const { Cell::new(None) };
        /// Middles of stretches drives placed (and did not check).
        static MIDDLES: Cell<usize> = const { Cell::new(0) };
        /// Joins of a curve worked out.
        static JOINS: Cell<usize> = const { Cell::new(0) };
        /// Positions drives checked between a clear position and one found passing in.
        static NARROWED: Cell<usize> = const { Cell::new(0) };
    }

    pub(crate) fn checked() {
        CHECKED.with(|c| c.set(c.get() + 1));
    }

    /// Positions drives checked for contact since the last call.
    pub(crate) fn take_checked() -> usize {
        CHECKED.with(|c| c.replace(0))
    }

    pub(crate) fn narrowed() {
        NARROWED.with(|c| c.set(c.get() + 1));
    }

    /// Positions drives checked between a clear position and one found passing in since the last call.
    pub(crate) fn take_narrowed() -> usize {
        NARROWED.with(|c| c.replace(0))
    }

    pub(crate) fn middle() {
        MIDDLES.with(|c| c.set(c.get() + 1));
    }

    /// Middles of stretches drives placed since the last call.
    pub(crate) fn take_middles() -> usize {
        MIDDLES.with(|c| c.replace(0))
    }

    /// Lets a drive check at most `n` positions (`None`: what the budgets allow).
    pub(crate) fn checks(n: Option<usize>) {
        CHECKS.with(|c| c.set(n));
    }

    /// `allowed`, or fewer where a test set fewer.
    pub(crate) fn checks_allowed(allowed: usize) -> usize {
        CHECKS.with(|c| c.get()).map_or(allowed, |n| n.min(allowed))
    }

    pub(crate) fn passed() {
        PASSED.with(|c| c.set(c.get() + 1));
    }

    /// Ride ends found passing into a part since the last call.
    pub(crate) fn take_passed() -> usize {
        PASSED.with(|c| c.replace(0))
    }

    pub(crate) fn curves(on: bool) {
        OFF.with(|c| c.set(!on));
    }

    pub(crate) fn budget(placements: Option<usize>) {
        BUDGET.with(|c| c.set(placements));
    }

    pub(crate) fn drive() {
        DRIVES.with(|c| c.set(c.get() + 1));
    }

    pub(crate) fn joining() {
        JOINS.with(|c| c.set(c.get() + 1));
    }

    /// Joins of a curve worked out (past what was declined or refused before) since the last call.
    pub(crate) fn take_joins() -> usize {
        JOINS.with(|c| c.replace(0))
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
    let i = entry_of(&store, &rd)?;
    store.verify_in(s, i, fp, Some(&rd.geometry)).then_some(rd)
}

/// The entry `rd` rides on, where the store still keeps it.
fn entry_of(store: &super::contact_curves::ContactCurves, rd: &Riding) -> Option<usize> {
    let i = store.by_id(rd.entry)?;
    let e = store.entries().get(i)?;
    (e.fingerprint == rd.fingerprint && e.pair == rd.pair && e.coords == rd.coords).then_some(i)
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
pub(crate) fn ride(
    s: &mut Session,
    asked: &joints::Reach,
    plain: &joints::Reached,
    rd: Box<Riding>,
    budget: &mut Budget,
) -> Option<(Rode, Box<Riding>)> {
    let store = s.contact_curves.clone();
    let mut store = store.lock().unwrap_or_else(PoisonError::into_inner);
    let i = entry_of(&store, &rd)?;
    let Kind::Curve(curve) = &mut store.entry_mut(i)?.kind else { return None };
    let done = step(s, asked, plain, rd, curve, budget);
    keep_measures(&mut store, done.as_ref());
    done
}

/// Where a step measured the other pairs, kept for the design's next rides.
fn keep_measures(store: &mut super::contact_curves::ContactCurves, done: Option<&(Rode, Box<Riding>)>) {
    if let Some((_, rd)) = done {
        store.keep_measures(rd.fingerprint, &rd.candidates, rd.watches.iter().map(|w| w.at.clone()));
    }
}

/// After a reach's drive stopped on `stop` (where `s` stands): the curve of the two, where two of the
/// design's free values move them, joined where it stands, and the rest of the step along it. `None`
/// (and `s` as it was) where there is none or it can't follow it: today's slide.
pub(crate) fn join(
    s: &mut Session,
    asked: &joints::Reach,
    plain: &joints::Reached,
    stop: &ContactStop,
    budget: &mut Budget,
) -> Option<(Rode, Box<Riding>)> {
    // A ride of this reach spent what it may build: today's slide.
    if budget.spent() {
        return no("the reach has built all it may");
    }
    let fp = fingerprint(s);
    let store = s.contact_curves.clone();
    let mut store = store.lock().unwrap_or_else(PoisonError::into_inner);
    // Declined here before for a reason of the design alone (of the pair, or of the part the reach
    // takes): today's slide, at once.
    let key = (stop.a.as_str(), stop.b.as_str());
    let grab_key = (asked.occurrence, asked.path.as_slice());
    if store.declined(fp, key, None) || store.declined(fp, key, Some(grab_key)) {
        return no("declined before");
    }
    // Refused before for where it stopped, all it is worked out from the same: refused again at once.
    let state = state_of(s);
    if store.refused(fp, &state, key) {
        return no("where it stopped is not on the curve (as before)");
    }
    #[cfg(test)]
    counts::joining();
    let candidates = free_values(s)?;
    let geometry = ContactGeometry::new(s).ok()?;
    // (A pair one value moves is refused before its stops are scanned for: a ride has no use for them.)
    let i = match store.find_or_start_in(s, stop, &candidates, fp, Some(&geometry), false) {
        Ok(i) => i,
        Err(e) => {
            if matches!(e, Uncovered::NotAPair | Uncovered::NotFlat | Uncovered::MoreThanTwo(_) | Uncovered::Dependent | Uncovered::OneValue) {
                store.decline(fp, key, None);
            }
            return no(&format!("not covered: {e:?}"));
        }
    };
    let Some(Kind::Curve(c)) = store.entries().get(i).map(|e| &e.kind) else {
        store.decline(fp, key, None);
        return no("one value or none moves the two");
    };
    let curve_pair = c.pair.clone();
    let watched = store.watched(s, fp, &candidates, &geometry, &curve_pair);
    let entry = store.entry_mut(i)?;
    let (id, pair, coords) = (entry.id, entry.pair, entry.coords.clone());
    let Kind::Curve(curve) = &mut entry.kind else { return None };
    let coords: [Coord; 2] = [*coords.first()?, *coords.get(1)?];
    let values = values_of(s, &coords)?;
    let ground = Ground::of(s);
    let mut rig = Rig::new_in(&ground, s, &curve.pair, &coords, Some(&geometry)).ok()?;
    let limits = limits_of(&s.doc, &coords);
    let built = curve.segments() > 0;
    if !built {
        // Half of what may be built forward, the rest back.
        let p0 = rig.placements;
        build(curve, &mut rig, &limits, Dir::Forward, JOIN_NODES, &mut Budget(budget.0 / 2));
        budget.0 = budget.0.saturating_sub(rig.placements - p0);
        build(curve, &mut rig, &limits, Dir::Back, JOIN_NODES, budget);
    }
    let (at, off) = curve.locate(values)?;
    if off > JOIN_NEAR {
        // Up to here, nothing but the design, the stop's two parts and the store was asked (not the
        // reach, nor its building budget where nothing was built): kept, so that the same stop again,
        // as a drag held there comes back to it, is refused without working it out.
        if built {
            store.refuse(fp, state, key, i);
        }
        return no("where it stopped is not on the curve");
    }
    let gap = match rig.gap_at(&values) {
        Some(super::contact_curves::At::Clear(g)) => g,
        _ => return no("where it stopped is not clear"),
    };
    let names = (curve.pair.names.0.clone(), curve.pair.names.1.clone());
    // Which of the two move the point the reach takes, before the rest is made ready.
    let grab = movers(&mut rig, asked, values)?;
    let others = grab == [true, true] && others_move(s, &mut rig, asked, values, &coords, &candidates)?;
    if others {
        drop(rig);
        store.decline(fp, key, Some(grab_key));
        return no("other free values move the point too");
    }
    drop(rig);
    let watches = watched.into_iter().map(Watch::of).collect();
    let rd = Box::new(Riding {
        entry: id,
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
        candidates,
        grab: Some((asked.occurrence, asked.path.clone(), grab, others)),
        last: None,
    });
    let done = step(s, asked, plain, rd, curve, budget);
    keep_measures(&mut store, done.as_ref());
    done
}

impl Watch {
    /// A pair of bodies watched along the way, by what moves it (as the session's store keeps it for
    /// the design: measured where a drag first joins a curve of it).
    fn of(w: Watched) -> Watch {
        let moved = match w.moved_by.as_deref() {
            None => Moved::Any,
            Some([]) => Moved::Never,
            Some([c]) => Moved::One(*c),
            Some(more) => Moved::Many(more.to_vec()),
        };
        #[cfg(test)]
        let moved = if counts::NEVER.with(std::cell::Cell::get) { Moved::Never } else { moved };
        Watch { bodies: w.bodies, names: w.names, moved, at: w.at }
    }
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
    /// Where both values move the point: the place along the touch nearest the target, short of it.
    Nearest,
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
/// into along which the reach goes on away from the knot (`goes`, of the place and the way away);
/// else stuck.
fn decide(
    curve: &Curve,
    sides: &[(Where, Dir)],
    want: [f64; 2],
    at: [f64; 2],
    band: f64,
    mut goes: impl FnMut(Where, Dir) -> Option<bool>,
) -> Option<AtKnot> {
    let mut pressed = false;
    for &(w, d) in sides {
        let side = curve.clear_side(w)?;
        if side[0] * (want[0] - at[0]) + side[1] * (want[1] - at[1]) > LEAVE_BANDS * band {
            continue;
        }
        pressed = true;
        if goes(w, d)? {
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
fn step(
    s: &mut Session,
    asked: &joints::Reach,
    plain: &joints::Reached,
    mut rd: Box<Riding>,
    curve: &mut Curve,
    budget: &mut Budget,
) -> Option<(Rode, Box<Riding>)> {
    let ground = Ground::of(s);
    let mut rig = Rig::new_in(&ground, s, &curve.pair, &curve.coords, Some(&rd.geometry)).ok()?;
    let coords = curve.coords;
    let limits = limits_of(&s.doc, &coords);
    let v0 = values_of(s, &coords)?;
    let band = curve.target / TARGET_BANDS;
    // Which of the two move the point it takes (the rig as the design stands).
    let (movers, others) = match &rd.grab {
        Some((occ, path, m, o)) if *occ == asked.occurrence && *path == asked.path => (*m, *o),
        _ => {
            let m = movers(&mut rig, asked, v0)?;
            let o = m == [true, true] && others_move(s, &mut rig, asked, v0, &coords, &free_values(s)?)?;
            rd.grab = Some((asked.occurrence, asked.path.clone(), m, o));
            (m, o)
        }
    };
    let wanted = |(id, i): Coord, now: f64| plain.values.get(&id).and_then(|q| q.get(i)).copied().unwrap_or(now);
    let want = [wanted(coords[0], v0[0]), wanted(coords[1], v0[1])];
    let both = movers == [true, true];
    if movers == [false, false] {
        return no("neither value moves the point");
    }
    if others {
        return no("other free values move the point too");
    }
    // The other values the reach moves: the plain reach's, all the way where both move the point.
    let start: Vec<(u64, Vec<f64>)> =
        plain.values.keys().filter_map(|id| Some((*id, s.doc.assembly.joints.iter().find(|j| j.id == *id)?.values.clone()))).collect();
    let extra: Vec<(u64, Vec<f64>)> = plain.values.iter().map(|(id, q)| (*id, q.clone())).collect();
    if both {
        rig.set_extra(extra.clone());
    }
    let single = if movers[0] { 0 } else { 1 };
    let mut leader = single;
    let target0 = want[leader];
    let frames0 = rd.geometry.frames(s).ok()?;
    let went = if both {
        let way = Ways { limits: &limits, extra: &extra, want, v0, band };
        let went = along_both(curve, &mut rig, &mut rd, asked, &way, frames0.clone(), budget)?;
        // Short of the target, and left behind by the pointer's move since the last step: the step
        // follows that move instead where the touch lets it.
        match follow(&mut rig, asked, rd.last, v0, &went) {
            Some((to, kept, moved)) => {
                let followed = along_both(curve, &mut rig, &mut rd, &to, &way, frames0, budget).filter(|f| f.ending != Ending::Leaves);
                let went = match followed.map(|f| (kept_by(&mut rig, asked, v0, &f, moved), f)) {
                    Some((Some(k), f)) if k - kept >= FOLLOWS * moved.len() => f,
                    _ => went,
                };
                rig.place(&went.at);
                went
            }
            None => went,
        }
    } else {
        let mut w = rd.at;
        let mut ending = Ending::There;
        let mut stuck = false;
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
                let goes = |p: Where, d: Dir| -> Option<bool> { Some(curve.tangent(p)?[single] * d.sign() * (want[single] - v0[single]) > 0.0) };
                match decide(curve, &sides, want, v0, band, goes)? {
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
        let shift = turns(curve, w, v0)?;
        let pieces = vec![(curve.node(w.seg)?.piece, None)];
        Went { w, at: v0, shift, ending, stuck, dir: Dir::Forward, limited: None, pieces, frames_at: frames0 }
    };
    let Went { mut w, mut at, mut shift, mut ending, stuck, mut dir, mut limited, mut pieces, mut frames_at } = went;
    let mut builds = 0;
    let mut crossed: Option<Dir> = None;
    if both {
        leader = lead(curve, w)?;
    }
    // Where one value moves the point: the curve followed to where the plain reach takes it.
    for _ in 0..if stuck || both { 0 } else { PIECES * ROUNDS } {
        let target = target0;
        rig.set_extra(extra_at(&start, &extra, fraction(v0[leader], at[leader], target0)));
        let Some(t) = curve.tangent(w) else { return no("no tangent") };
        dir = if t[leader] * (target - at[leader]) >= 0.0 { Dir::Forward } else { Dir::Back };
        let lim = shifted(&limits, shift);
        let mut adv = curve.advance(w, fix(leader, target - shift[leader]), &lim)?;
        if adv.clip == Some(Clip::End) {
            builds += 1;
            rig.set_extra(Vec::new());
            let Some(built) = build(curve, &mut rig, &lim, dir, BUILD, budget) else {
                return no("the curve is built no further (the reach has built all it may)");
            };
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
        rig.set_extra(extra_at(&start, &extra, fraction(v0[leader], next[leader], target0)));
        let along = |t: f64| curve.advance(w, fix(leader, t - shift[leader]), &[None, None]).map(|a| [a.at[0] + shift[0], a.at[1] + shift[1]]);
        let (way, frames) = match check_way(&mut rig, curve, &mut rd, &along, Some(leader), None, (at[leader], at), (next[leader], next), &frames_at)
        {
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
            None => break,
            Some(Clip::Knot) => {
                // Where the reach on the next piece asks back over the knot it just crossed, the knot is
                // as near as it gets.
                if crossed.is_some_and(|d| d != dir) {
                    pieces.pop();
                    break;
                }
                if past_knot(curve, w, dir).is_none() {
                    rig.set_extra(Vec::new());
                    build(curve, &mut rig, &lim, dir, BUILD, budget);
                }
                // (Built on, the curve's nodes keep their places: `w` stays where it was.)
                let Some(past) = past_knot(curve, w, dir) else { return no("a knot at the end of what is built") };
                // On along the next piece where the curve runs on smoothly (a round running into an
                // edge). Where it turns (a corner): the move to the clear side of the piece beyond ends
                // the touch there; else on along it where the reach goes on along it, else nothing is
                // left free.
                if !smooth(curve, w, past)? {
                    let from = at;
                    let goes = |p: Where, d: Dir| Some(curve.tangent(p)?[single] * d.sign() * (target0 - from[single]) > 0.0);
                    match decide(curve, &[(past, dir)], want, at, band, goes)? {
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
                crossed = Some(dir);
                pieces.push((curve.node(if dir == Dir::Forward { past.seg } else { past.seg + 1 })?.piece, Some(frames_at.clone())));
                w = past;
                at = curve.point(w).map(|x| [x[0] + shift[0], x[1] + shift[1]])?;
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
    let f = fraction(v0[leader], at[leader], want[leader]);
    rig.set_extra(extra_at(&start, &extra, if both { 1.0 } else { f }));
    // At a limit, with the limited value held there.
    let end = settle(curve, &mut rig, limited.unwrap_or(leader), at, rd.gap)?;
    // Where both values move the point and nothing stopped it short: the touch held stops it where it
    // is still short of the target.
    if both && ending == Ending::There && point_of(&rig, asked).is_some_and(|p| p.dist(asked.to) > joints::REACH_TOL) {
        ending = Ending::Nearest;
    }
    // Where it ends on the curve, before the design moves: nothing after the commit may fail.
    let there = curve.locate(end)?.0;
    let mut rode = commit(s, &mut rig, &rd, curve, ending, &pieces, f)?;
    rode.alone = both;
    #[cfg(test)]
    counts::rode(rig.placements);
    // Where it ends, for the next step; and the curve built on ahead of it, with what is left to build.
    rd.at = there;
    rd.values = values_of(s, &coords).unwrap_or(end);
    rd.last = Some((asked.point, asked.to));
    rig.set_extra(Vec::new());
    if ahead(curve, rd.at, dir, AHEAD) < AHEAD
        && let Some(t) = turns(curve, rd.at, rd.values)
    {
        let lim = shifted(&limits, t);
        build(curve, &mut rig, &lim, dir, BUILD, budget);
    }
    Some((rode, rd))
}

/// Where a step got along the curve before it is settled onto the touch: the place, the turns to add
/// to the curve's values there, how it ended, whether it stood still at a knot, the way it last went,
/// the value at a limit, the pieces it went along (with the frames where each was left) and the
/// frames where it ends.
struct Went {
    w: Where,
    at: [f64; 2],
    shift: [f64; 2],
    ending: Ending,
    stuck: bool,
    dir: Dir,
    limited: Option<usize>,
    pieces: Vec<(u32, Option<Vec<Mat>>)>,
    frames_at: Vec<Mat>,
}

/// What a step where both values move the point goes by, whatever it goes toward: the design's
/// limits of the two, the other values the reach moves, the two values the plain reach takes (which
/// side of the touch it moves to), where the step starts, and the touch band.
struct Ways<'a> {
    limits: &'a [Option<(f64, f64)>; 2],
    extra: &'a [(u64, Vec<f64>)],
    want: [f64; 2],
    v0: [f64; 2],
    band: f64,
}

/// Where both values move the point: from where the step starts (`rd.at`), piece by piece, the place
/// along the curve nearest `asked`'s target (at a knot it stands at, on along the piece that brings
/// the point nearer). `None` where it can't be followed.
fn along_both(
    curve: &mut Curve,
    rig: &mut Rig,
    rd: &mut Riding,
    asked: &joints::Reach,
    way: &Ways,
    frames0: Vec<Mat>,
    budget: &mut Budget,
) -> Option<Went> {
    let Ways { limits, extra, want, v0, band } = *way;
    let mut w = rd.at;
    let mut ending = Ending::There;
    let mut stuck = false;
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
            let lim = shifted(limits, turns(curve, w, v0)?);
            let goes = |p: Where, d: Dir| -> Option<bool> { nearer(curve, rig, asked, &lim, turns(curve, p, v0)?, p, d) };
            match decide(curve, &sides, want, v0, band, goes)? {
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
    let mut at = v0;
    let mut shift = turns(curve, w, v0)?;
    let mut dir = Dir::Forward;
    let mut pieces: Vec<(u32, Option<Vec<Mat>>)> = vec![(curve.node(w.seg)?.piece, None)];
    let mut builds = 0;
    let mut limited: Option<usize> = None;
    let mut frames_at = frames0;
    // Piece by piece, the place along the curve nearest the target.
    for _ in 0..if stuck { 0 } else { PIECES } {
        let lim = shifted(limits, shift);
        let from = (w, at);
        let found = nearest(curve, rig, asked, &lim, shift, w, extra, &mut builds, budget)?;
        dir = if found.by >= 0.0 { Dir::Forward } else { Dir::Back };
        let next = [found.adv.at[0] + shift[0], found.adv.at[1] + shift[1]];
        // The way there, against the other pairs.
        let along = |t: f64| curve.walk(from.0, t, &[None, None]).map(|(a, _)| [a.at[0] + shift[0], a.at[1] + shift[1]]);
        let turn = path_turn(curve, &along, found.by)?;
        let (way, frames) = match check_way(rig, curve, rd, &along, None, Some(turn), (0.0, from.1), (found.by, next), &frames_at) {
            Some(x) => x,
            None => return no("the way can't be proved clear of the other pairs"),
        };
        frames_at = frames;
        if let Way::Stop(t, k) = way {
            // Short of it, where the second touch is met.
            let (short, _) = curve.walk(from.0, t, &lim)?;
            w = short.to;
            at = [short.at[0] + shift[0], short.at[1] + shift[1]];
            ending = Ending::Second(k);
            break;
        }
        w = found.adv.to;
        at = next;
        shift = turns(curve, w, at)?;
        match found.adv.clip {
            None => break,
            Some(Clip::Limit(c)) => {
                limited = Some(c);
                ending = Ending::Limit(c);
                break;
            }
            Some(Clip::Knot) => {
                if past_knot(curve, w, dir).is_none() {
                    rig.set_extra(Vec::new());
                    build(curve, rig, &lim, dir, BUILD, budget);
                    rig.set_extra(extra.to_vec());
                }
                let Some(past) = past_knot(curve, w, dir) else { return no("a knot at the end of what is built") };
                // On along the next piece where the curve runs on smoothly; at a corner, the move to the
                // clear side of the piece beyond ends the touch there; else on along it where that brings
                // the point nearer, else nothing is left free.
                if !smooth(curve, w, past)? {
                    let goes = |p: Where, d: Dir| nearer(curve, rig, asked, &lim, shift, p, d);
                    match decide(curve, &[(past, dir)], want, at, band, goes)? {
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
                pieces.push((curve.node(if dir == Dir::Forward { past.seg } else { past.seg + 1 })?.piece, Some(frames_at.clone())));
                w = past;
                at = curve.point(w).map(|x| [x[0] + shift[0], x[1] + shift[1]])?;
            }
            Some(Clip::End) => return no(&format!("the curve is built no further ({builds} builds, {} placements left)", budget.0)),
            Some(Clip::Fold) | Some(Clip::NotOnCurve) => return no("off the curve"),
        }
    }
    Some(Went { w, at, shift, ending, stuck, dir, limited, pieces, frames_at })
}

/// Where both values move the point and the step went (`went`) short of the target, at a knot it
/// can't leave or where the miss is least along the touch: whether the pointer has left it behind.
/// The pointer moved from `last` (the point and target of the step before, which rode this curve)
/// by at least a hair, and the step took the point less than [`KEEPS`] of that move along it: the
/// reach toward where the point would be had it gone with the pointer (its place at the step's start
/// plus the pointer's move), and how far along the pointer's move the step took it. `None` else.
fn follow(rig: &mut Rig, asked: &joints::Reach, last: Option<(Vec3, Vec3)>, v0: [f64; 2], went: &Went) -> Option<(joints::Reach, f64, Vec3)> {
    let (point, to) = last?;
    // The same point held (to its rounding: a drag gives it anew each frame, from where it is now).
    if point.dist(asked.point) > joints::REACH_TOL || !matches!(went.ending, Ending::There | Ending::Corner) {
        return None;
    }
    let moved = asked.to - to;
    let len = moved.len();
    if !(len > joints::REACH_TOL) {
        return None;
    }
    if !rig.place(&went.at) || point_of(rig, asked)?.dist(asked.to) <= joints::REACH_TOL {
        return None;
    }
    let kept = kept_by(rig, asked, v0, went, moved)?;
    if kept >= KEEPS * len {
        return None;
    }
    rig.place(&v0);
    let from = point_of(rig, asked)?;
    // Not where the pointer comes back towards the point: it is waited for.
    if to.dist(from) - asked.to.dist(from) > TOWARDS * len {
        rig.place(&went.at);
        return None;
    }
    Some((joints::Reach { to: from + moved, ..asked.clone() }, kept, moved))
}

/// How far (mm) the step `went` took the point along the pointer's move `moved`, from where it was at
/// the step's start (`v0`).
fn kept_by(rig: &mut Rig, asked: &joints::Reach, v0: [f64; 2], went: &Went, moved: Vec3) -> Option<f64> {
    if !rig.place(&v0) {
        return None;
    }
    let from = point_of(rig, asked)?;
    if !rig.place(&went.at) {
        return None;
    }
    let to = point_of(rig, asked)?;
    Some((to - from).dot(moved) / moved.len())
}

/// A look along the curve where both values move the point: how far it went in the curve's measure
/// (signed), where it ended and how, and how far the point is from the target there (the mechanism
/// placed at the curve's values; infinite where it can't be).
#[derive(Clone, Copy)]
struct Look {
    by: f64,
    adv: Advanced,
    miss: f64,
    point: Option<solidcraft_kernel::api::record::Vec3>,
}

/// Where both values move the point: from `w`, the place along the curve's piece nearest the target,
/// the nearest from where it stands (the way the miss falls, widened until it rises, then narrowed to
/// [`NEAREST`] of the point's travel); or where the piece ends short of it on the way (a knot, a limit,
/// where the curve is built no further), the curve built on where it ends (within `budget`). Every
/// look a placement of the rig at the curve's values.
#[allow(clippy::too_many_arguments)]
fn nearest(
    curve: &mut Curve,
    rig: &mut Rig,
    asked: &joints::Reach,
    lim: &[Option<(f64, f64)>; 2],
    shift: [f64; 2],
    w: Where,
    extra: &[(u64, Vec<f64>)],
    builds: &mut usize,
    budget: &mut Budget,
) -> Option<Look> {
    let looks = std::cell::Cell::new(0);
    let mut look = |curve: &mut Curve, rig: &mut Rig, by: f64| -> Option<Look> {
        looks.set(looks.get() + 1);
        let (mut adv, mut went) = curve.walk(w, by, lim)?;
        while adv.clip == Some(Clip::End) && *builds < BUILDS {
            *builds += 1;
            rig.set_extra(Vec::new());
            let built = build(curve, rig, lim, if by >= 0.0 { Dir::Forward } else { Dir::Back }, BUILD, budget);
            rig.set_extra(extra.to_vec());
            // Nothing left to build with: it ends where the curve is built to.
            let Some(built) = built else { break };
            if built.added == 0 {
                if let End::Limit { coord, value } = built.end {
                    // Built to a limit: it stops there.
                    adv.clip = Some(Clip::Limit(coord));
                    adv.at[coord] = value;
                }
                break;
            }
            (adv, went) = curve.walk(w, by, lim)?;
        }
        let x = [adv.at[0] + shift[0], adv.at[1] + shift[1]];
        let point = if rig.place(&x) { point_of(rig, asked) } else { None };
        let miss = point.map_or(f64::INFINITY, |p| p.dist(asked.to));
        Some(Look { by: went, adv, miss, point })
    };
    let here = look(curve, rig, 0.0)?;
    let (ahead, back) = (look(curve, rig, PROBE)?, look(curve, rig, -PROBE)?);
    // The way the miss falls (not where a look went nowhere: a knot or a limit there).
    let falls = |l: &Look| l.by != 0.0 && l.miss < here.miss;
    let first = match (falls(&ahead), falls(&back)) {
        (false, false) => return Some(here),
        (true, false) => ahead,
        (false, true) => back,
        (true, true) => {
            if ahead.miss <= back.miss {
                ahead
            } else {
                back
            }
        }
    };
    if first.adv.clip.is_some() {
        return Some(first);
    }
    let sign = first.by.signum();
    // The first step: to where the miss is least along the curve's line here.
    let (p0, p1) = (here.point?, first.point?);
    let dp = [p1.x - p0.x, p1.y - p0.y, p1.z - p0.z];
    let m = [asked.to.x - p0.x, asked.to.y - p0.y, asked.to.z - p0.z];
    let travel = (dp[0] * dp[0] + dp[1] * dp[1] + dp[2] * dp[2]).sqrt();
    let lin = if travel > 0.0 { PROBE * (dp[0] * m[0] + dp[1] * m[1] + dp[2] * m[2]) / (travel * travel) } else { 0.0 };
    let tol = (NEAREST * PROBE / travel.max(f64::MIN_POSITIVE)).min(NEAREST_ALONG);
    // A bracket (a, b, c), as far along as each is: the miss at b below both.
    let (mut a, mut b) = (here, first);
    let mut c = look(curve, rig, sign * lin.clamp(2.0 * PROBE, 4.0))?;
    loop {
        if c.miss > b.miss {
            break;
        }
        // Still falling where the piece ends: there.
        if c.adv.clip.is_some() || looks.get() > LOOKS {
            return Some(c);
        }
        let x = c.by.abs() + WIDEN * (c.by.abs() - b.by.abs());
        (a, b) = (b, c);
        c = look(curve, rig, sign * x)?;
    }
    // Narrowed (Brent's method: parabolas, golden sections where they don't help).
    const CGOLD: f64 = 0.381_966_011_250_105;
    let (mut lo, mut hi) = (a.by.abs(), c.by.abs());
    let (mut x, mut fx) = (b.by.abs(), b.miss);
    let (mut v, mut fv, mut wx, mut fw) = (x, fx, x, fx);
    let (mut d, mut e) = (0.0f64, 0.0f64);
    while looks.get() <= LOOKS {
        let xm = 0.5 * (lo + hi);
        let tol1 = tol.max(1e-12 * x.abs());
        let tol2 = 2.0 * tol1;
        if (x - xm).abs() <= tol2 - 0.5 * (hi - lo) {
            break;
        }
        let mut golden = true;
        if e.abs() > tol1 {
            let r = (x - wx) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - wx) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let last = e;
            e = d;
            if p.abs() < (0.5 * q * last).abs() && p > q * (lo - x) && p < q * (hi - x) {
                d = p / q;
                let u = x + d;
                if u - lo < tol2 || hi - u < tol2 {
                    d = tol1.copysign(xm - x);
                }
                golden = false;
            }
        }
        if golden {
            e = if x >= xm { lo - x } else { hi - x };
            d = CGOLD * e;
        }
        let u = if d.abs() >= tol1 { x + d } else { x + tol1.copysign(d) };
        let fu = look(curve, rig, sign * u)?.miss;
        if fu <= fx {
            if u >= x {
                lo = x;
            } else {
                hi = x;
            }
            (v, fv) = (wx, fw);
            (wx, fw) = (x, fx);
            (x, fx) = (u, fu);
        } else {
            if u < x {
                lo = u;
            } else {
                hi = u;
            }
            if fu <= fw || wx == x {
                (v, fv) = (wx, fw);
                (wx, fw) = (u, fu);
            } else if fu <= fv || v == x || v == wx {
                (v, fv) = (u, fu);
            }
        }
    }
    look(curve, rig, sign * x)
}

/// Where both values move the point: whether going `d` along the curve from `p` (at a knot) brings the
/// point nearer the target.
fn nearer(curve: &Curve, rig: &mut Rig, asked: &joints::Reach, lim: &[Option<(f64, f64)>; 2], shift: [f64; 2], p: Where, d: Dir) -> Option<bool> {
    let mut miss = |at: [f64; 2]| -> Option<f64> {
        let x = [at[0] + shift[0], at[1] + shift[1]];
        Some(if rig.place(&x) { point_of(rig, asked)?.dist(asked.to) } else { f64::INFINITY })
    };
    let (here, _) = curve.walk(p, 0.0, lim)?;
    let (on, went) = curve.walk(p, d.sign() * PROBE, lim)?;
    if went == 0.0 {
        return Some(false);
    }
    let m0 = miss(here.at)?;
    Some(miss(on.at)? < m0)
}

/// The most an angle of the two turns along `along` from 0 to `by`, per 1/`SAMPLES` of the way, times
/// `SAMPLES`: what the way's stretches are cut by.
fn path_turn(curve: &Curve, along: &dyn Fn(f64) -> Option<[f64; 2]>, by: f64) -> Option<f64> {
    const SAMPLES: usize = 32;
    let mut last = along(0.0)?;
    let mut most: f64 = 0.0;
    for k in 1..=SAMPLES {
        let x = along(by * k as f64 / SAMPLES as f64)?;
        let turn = (0..2).filter(|i| curve.periods[*i].is_some()).map(|i| (x[i] - last[i]).abs()).fold(0.0, f64::max);
        most = most.max(turn);
        last = x;
    }
    Some(most * SAMPLES as f64)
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

/// Whether a free value of the design other than the two (of `candidates`) moves the point the reach
/// takes, the rig at `v0` (placed there after).
fn others_move(s: &Session, rig: &mut Rig, asked: &joints::Reach, v0: [f64; 2], coords: &[Coord; 2], candidates: &[Coord]) -> Option<bool> {
    rig.place(&v0);
    let p0 = point_of(rig, asked)?;
    let mut moves = false;
    for &(id, i) in candidates.iter().filter(|c| !coords.contains(c)) {
        let Some(mut q) = s.doc.assembly.joints.iter().find(|j| j.id == id).map(|j| j.values.clone()) else { continue };
        let Some(v) = q.get_mut(i) else { continue };
        *v += NUDGE;
        rig.set_extra(vec![(id, q)]);
        // One that opens a loop counts as moving it.
        moves = !rig.place(&v0) || point_of(rig, asked).is_none_or(|p| p.dist(p0) > 1e-9);
        if moves {
            break;
        }
    }
    rig.set_extra(Vec::new());
    rig.place(&v0);
    Some(moves)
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

/// The way from `from` to `to` (design values on the curve, `along` the place at a measure of the way
/// from `ta` to `tb`: the leading value `leader` where one value is followed, else the curve's own,
/// with `turn` the most an angle turns on it), against the other pairs: each pair a value that changes
/// moves, and each pair that moved on a stretch whatever its class says, either proved clear (no point
/// of the two moves further toward the other than their gap where it was last measured), or, for a
/// pair one of the two values moves, the first place along the way where it stops the step. `None`
/// where a pair can't be proved clear. With the frames of the bodies at `to`.
#[allow(clippy::too_many_arguments)]
fn check_way(
    rig: &mut Rig,
    curve: &Curve,
    rd: &mut Riding,
    along: &dyn Fn(f64) -> Option<[f64; 2]>,
    leader: Option<usize>,
    turn: Option<f64>,
    (ta, from): (f64, [f64; 2]),
    (tb, to): (f64, [f64; 2]),
    frames_from: &[Mat],
) -> Option<(Way, Vec<Mat>)> {
    // The stretches: no angle of the two changes more than STRETCH on one.
    let turn = turn.unwrap_or_else(|| (0..2).filter(|k| curve.periods[*k].is_some()).map(|k| (to[k] - from[k]).abs()).fold(0.0, f64::max));
    let parts = ((turn / STRETCH).ceil() as usize).clamp(1, 64);
    // Where a stretch starts, in the way's measure.
    let key = |x: [f64; 2], t: f64| leader.map_or(t, |l| x[l]);
    let mut last = (from, frames_from.to_vec(), ta);
    for k in 1..=parts {
        let t = ta + (tb - ta) * k as f64 / parts as f64;
        let x = if k == parts { to } else { along(t)? };
        rig.place(&x);
        let frames = rd.geometry.frames(rig.session()).ok()?;
        let moving = |c: &Coord| {
            let i = curve.coords.iter().position(|x| x == c);
            i.is_some_and(|i| last.0[i] != x[i])
        };
        for (n, watch) in rd.watches.iter_mut().enumerate() {
            let classed = match &watch.moved {
                Moved::Never => false,
                Moved::One(c) => moving(c) || !curve.coords.contains(c),
                Moved::Many(cs) => cs.iter().any(|c| moving(c) || !curve.coords.contains(c)),
                Moved::Any => true,
            };
            // The class was taken at one pose and may be wrong at this one: a pair it leaves out is left
            // out only where the two did not move against each other on the stretch.
            if !classed && rd.geometry.relative_travel(watch.bodies, &last.1, &frames)? <= STILL {
                continue;
            }
            if clear_between(&rd.geometry, watch, &last.1, &frames)? {
                continue;
            }
            match &watch.moved {
                Moved::One(c) if curve.coords.contains(c) => {
                    if let Some(stop) = second_touch(rig, &rd.geometry, watch, along, (key(last.0, last.2), &last.1), (t, &frames))? {
                        let at = rd.geometry.frames(rig.session()).ok()?;
                        return Some((Way::Stop(stop, n), at));
                    }
                }
                _ => return None,
            }
        }
        last = (x, frames, t);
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

/// Along the way from `(a, frames_a)` to `(b, frames_b)` (in its measure), where the watched pair
/// (one of the two values moves it) first comes within the target gap of a curve
/// ([`TARGET_BANDS`] touch bands) or nearer than it is at `a` where it is that near already: the
/// leading value there, from the clear side. `None` inside where the way is clear of it; `None` outer
/// where it can't be told.
#[allow(clippy::too_many_arguments)]
fn second_touch(
    rig: &mut Rig,
    geometry: &ContactGeometry,
    watch: &Watch,
    along: &dyn Fn(f64) -> Option<[f64; 2]>,
    (a, frames_a): (f64, &[Mat]),
    (b, frames_b): (f64, &[Mat]),
) -> Option<Option<f64>> {
    let band = geometry.touch_band();
    let gap_a = geometry.pair_gap(watch.bodies, frames_a).ok()?;
    let level = (TARGET_BANDS * band).min(gap_a);
    let p0 = rig.placements;
    let at = |rig: &mut Rig, t: f64| -> Option<(f64, Vec<Mat>)> {
        rig.place(&along(t)?);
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
fn commit(
    s: &mut Session,
    rig: &mut Rig,
    rd: &Riding,
    curve: &Curve,
    ending: Ending,
    pieces: &[(u32, Option<Vec<Mat>>)],
    fraction: f64,
) -> Option<Rode> {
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
        #[cfg(test)]
        counts::passed();
        back(s);
        return no("where it ends, parts pass into each other");
    }
    let Ok(frames) = rd.geometry.frames(s) else {
        back(s);
        return no("no frames where it ends");
    };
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
        Ending::Fold | Ending::Limit(_) | Ending::Nearest => {
            // As a slide reports it: the touch held stops it where the step ends; at a fold or a limit,
            // the hold's loop does not close past there.
            let Some(h) = report.held.last() else {
                back(s);
                return no("no touch held where it ends");
            };
            let (a, b) = (h.a.clone(), h.b.clone());
            if ending != Ending::Nearest {
                report.stopped_by_held_loop = Some(names(&a, &b));
            }
            Some(ContactStop { a, b, fraction: 1.0 })
        }
        Ending::Second(k) => {
            let Some(watch) = rd.watches.get(k) else {
                back(s);
                return no("the second touch is not watched");
            };
            report.nothing_left_free = Some(names(&watch.names.0, &watch.names.1));
            Some(ContactStop { a: watch.names.0.clone(), b: watch.names.1.clone(), fraction })
        }
    };
    Some(Rode { report, stop, moved, left: ending == Ending::Leaves, alone: false })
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
