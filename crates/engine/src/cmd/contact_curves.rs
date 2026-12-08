//! Contact curves: where two flat parts of a contact set stand a fixed distance apart, worked out
//! once and kept in the session, so that a drag can follow the touch instead of driving into it at
//! every step (P4, stage 1: built and proved here; no command uses them yet).
//!
//! For a pair whose place against each other depends on exactly two joint values (p, q) of the
//! mechanism, the curve in the (p, q) plane on which their exact gap ([`ContactGeometry::flat_gap`])
//! is [`TARGET_BANDS`] touch bands. It is traced by continuation from a place where the two touch,
//! both ways, in coordinates scaled so that a unit of each moves the pair about as far (mm): a step
//! along the tangent, then back onto the curve across it, so the folds where the curve turns back in p
//! or in q are passed like any other place. Between nodes the curve is a cubic Hermite, the nodes
//! close enough that its middle is within [`PREDICT_BANDS`] bands of the target gap. Where the pieces
//! of the two outlines that touch change, two nodes a hair apart end one piece and start the next
//! (a knot): which pieces touch is known on every stretch. A trace stops at the joints' limits (as
//! they are when it is extended), where it closes into a loop, or where its slice's nodes run out;
//! it can be extended again later, at either end.
//!
//! The curve only predicts: [`Curve::settle`] places the mechanism at a predicted value and finds the
//! exact gap again along the other value.
//!
//! For a pair one joint value moves, the values of it where the gap is the target ([`Stops`]); for
//! a pair none moves, nothing. Pairs three or more values move, and parts that are not flat, are not
//! covered.
use std::collections::VecDeque;
use std::f64::consts::PI;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use cad_geom::det::DetMath;
use solidcraft_doc::joints::{self, Joint};
use solidcraft_doc::{Document, Mat, ModelState, mat_inverse, mat_mul};
use solidcraft_feature_contact::{Shape, Touch, TouchKey};

use super::contact_sweep::{ContactGeometry, MemberKey, Spent, member_pair};
use crate::Session;
use crate::schema::joints::ContactStop;

/// The gap a curve holds, in touch bands ([`ContactGeometry::touch_band`]). A reach that stops on a
/// touch today leaves the two about 1.95 bands apart.
pub(crate) const TARGET_BANDS: f64 = 2.0;
/// How far (mm) from the target gap a place the curve predicts may be, in touch bands: the cubic
/// between two nodes is checked at its middle against it.
pub(crate) const PREDICT_BANDS: f64 = 0.1;
/// How near (mm) to the target a settled gap is.
pub(crate) const SETTLE_TOL: f64 = 1e-9;
/// How near (mm) to the target the gap at a node is.
const NODE_TOL: f64 = 1e-10;
/// The step (scaled mm) of the differences that give the gap's rate of change at a node.
const DIFF: f64 = 1e-4;
/// How far a joint value is moved (rad or mm) to see whether it moves a pair.
const PROBE: f64 = 1e-3;
/// A probe that moves no point of a pair further than this (mm) does not move it.
const MOVES: f64 = 1e-9;
/// The first step of a trace, and the least and the most (scaled mm).
const FIRST_STEP: f64 = 0.02;
const MIN_STEP: f64 = 1e-7;
const MAX_STEP: f64 = 2.0;
/// The most a step may turn the curve's direction (its cosine): more is a step too long.
const MAX_TURN: f64 = 0.866;
/// How far apart (scaled mm) the two nodes of a knot are at most.
const KNOT: f64 = 1e-9;
/// How many times a step that fails is tried again shorter.
const TRIES: usize = 40;
/// How many times the cubic between two nodes is cut in half to meet [`PREDICT_BANDS`].
const SPLITS: usize = 4;
/// How far a curve starts from where it is asked to (scaled mm), at most.
const SEED_REACH: f64 = 1.0;
/// Most placements one settle makes.
const SETTLE_PLACEMENTS: usize = 40;
/// Most nodes one curve keeps, and most bytes all of a session's curves and stops take.
pub(crate) const MAX_NODES: usize = 50_000;
pub(crate) const MAX_BYTES: usize = 16 << 20;
/// How near (scaled mm) a new start has to be to a curve built to be on it.
const ON_CURVE: f64 = 1e-6;
/// Most placements a scan for one value's stops makes.
const SCAN_PLACEMENTS: usize = 20_000;

/// A joint value: the joint, and which of its values.
pub(crate) type Coord = (u64, usize);
/// A body as [`ContactGeometry::body_name`] names it.
pub(crate) type BodyName = (Vec<u64>, usize);

/// Why a pair is not covered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Uncovered {
    /// Not two members of one contact set, or no contact geometry.
    NotAPair,
    /// A pair of their bodies is not flat along one direction.
    NotFlat,
    /// Three or more of the values given move the pair.
    MoreThanTwo(usize),
    /// Two values move the pair, but the same way.
    Dependent,
    /// The two pass into each other where it starts.
    Overlapping,
    /// No place at the target gap near where it starts.
    NoTouch,
    /// The gap does not change with the values where it starts.
    Singular,
    /// One value moves the pair, and its stops were not asked for.
    OneValue,
}

/// Two members of a contact set (occurrence ids) and their names.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Pair {
    pub(crate) a: u64,
    pub(crate) b: u64,
    pub(crate) names: (String, String),
}

impl Pair {
    /// The members named `a` and `b` in `s`.
    pub(crate) fn named(s: &Session, a: &str, b: &str) -> Option<Pair> {
        let id = |n: &str| s.doc.occurrences.iter().find(|o| o.name == n).map(|o| o.id);
        Some(Pair { a: id(a)?, b: id(b)?, names: (a.to_string(), b.to_string()) })
    }

    fn key(&self) -> (u64, u64) {
        (self.a.min(self.b), self.a.max(self.b))
    }
}

/// What a [`Rig`] is laid out from: the design as it stands.
pub(crate) struct Ground {
    base: Arc<Document>,
    state: Arc<ModelState>,
    held_contents: Vec<Joint>,
}

impl Ground {
    pub(crate) fn of(s: &Session) -> Ground {
        Ground { base: s.doc.clone(), state: s.model.state(), held_contents: s.doc.rigid_group_joints() }
    }
}

/// The mechanism placed at values of some of its joints and the gap of one pair measured, on a copy
/// of the session: the placement solve laid out once ([`joints::Prepared`]), as a drive lays it out.
pub(crate) struct Rig<'a> {
    ground: &'a Ground,
    prepared: Option<joints::Prepared<'a>>,
    t: Session,
    coords: Vec<Coord>,
    /// The values of `coords` in the design.
    pub(crate) from: Vec<f64>,
    held: joints::Held,
    /// The pair alone, and its pairs of bodies.
    geo: ContactGeometry,
    bodies: Vec<(usize, usize)>,
    /// The loops and errors the design has where it stands: not new where a placement has them.
    open: (Vec<u64>, Vec<u64>),
    pub(crate) placements: usize,
    pub(crate) target: f64,
    /// Values stored before the rig's own at every placement (not held): the other values a drag
    /// moves, so the parts they place stand where the step leaves them.
    extra: Vec<(u64, Vec<f64>)>,
}

/// What a placement shows of the pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum At {
    /// Clear of each other, this far apart (mm).
    Clear(f64),
    /// Touching, passing into each other, or a loop that can't close there.
    Blocked,
}

impl<'a> Rig<'a> {
    pub(crate) fn new(ground: &'a Ground, s: &Session, pair: &Pair, coords: &[Coord]) -> Result<Rig<'a>, Uncovered> {
        Self::new_in(ground, s, pair, coords, None)
    }

    /// [`Rig::new`] with the contact geometry of the whole design made already (`all`, of `s` as it
    /// stands): its pairs of the two are taken from a copy, not laid out again.
    pub(super) fn new_in(
        ground: &'a Ground,
        s: &Session,
        pair: &Pair,
        coords: &[Coord],
        all: Option<&ContactGeometry>,
    ) -> Result<Rig<'a>, Uncovered> {
        let mut geo = match all {
            Some(all) => all.clone(),
            None => ContactGeometry::new(s).map_err(|_| Uncovered::NotAPair)?,
        };
        geo.keep_pairs(|x, y| match (x, y) {
            (MemberKey::Occurrence(x), MemberKey::Occurrence(y)) => (*x == pair.a && *y == pair.b) || (*x == pair.b && *y == pair.a),
            _ => false,
        });
        let bodies: Vec<(usize, usize)> = (0..).map_while(|i| geo.pair_bodies(i)).collect();
        if bodies.is_empty() {
            return Err(Uncovered::NotAPair);
        }
        let value = |&(id, i): &Coord| s.doc.assembly.joints.iter().find(|j| j.id == id).and_then(|j| j.values.get(i).copied()).unwrap_or(0.0);
        let from: Vec<f64> = coords.iter().map(value).collect();
        let held = coords.iter().zip(&from).map(|(c, v)| (*c, *v)).collect();
        let prepared = joints::Prepared::new(&ground.base, &ground.state, &ground.held_contents);
        let target = TARGET_BANDS * geo.touch_band();
        let mut rig = Rig {
            ground,
            prepared,
            t: Session { place_exactly: true, ..s.scratch() },
            coords: coords.to_vec(),
            from,
            held,
            geo,
            bodies,
            open: Default::default(),
            placements: 0,
            target,
            extra: Vec::new(),
        };
        let from = rig.from.clone();
        let sol = rig.solve(&from);
        rig.open = (sol.conflicts.iter().map(|c| c.0).collect(), sol.errors.iter().map(|e| e.0).collect());
        Ok(rig)
    }

    /// Stores `extra` (joint, values) at every placement from now on, before the rig's own values.
    pub(crate) fn set_extra(&mut self, extra: Vec<(u64, Vec<f64>)>) {
        self.extra = extra;
    }

    /// The copy of the session the rig places.
    pub(crate) fn session(&self) -> &Session {
        &self.t
    }

    fn solve(&mut self, values: &[f64]) -> joints::Solution {
        if Arc::get_mut(&mut self.t.doc).is_none() {
            self.t.doc = Arc::new((*self.ground.base).clone());
        }
        let base = &self.ground.base;
        let doc = self.t.doc_mut();
        for (j, from) in doc.assembly.joints.iter_mut().zip(&base.assembly.joints) {
            j.values.clone_from(&from.values);
        }
        for (o, from) in doc.occurrences.iter_mut().zip(&base.occurrences) {
            o.transform = from.transform;
        }
        let mut stored: Vec<(u64, Vec<f64>)> = Vec::new();
        for (id, q) in &self.extra {
            if let Some(j) = doc.assembly.joints.iter_mut().find(|j| j.id == *id) {
                j.values.clone_from(q);
                stored.push((*id, q.clone()));
            }
        }
        for (&(id, i), v) in self.coords.iter().zip(values) {
            if let Some(j) = doc.assembly.joints.iter_mut().find(|j| j.id == id) {
                if j.values.len() <= i {
                    j.values.resize(i + 1, 0.0);
                }
                j.values[i] = *v;
                match stored.iter_mut().find(|(x, _)| *x == id) {
                    Some((_, q)) => q.clone_from(&j.values),
                    None => stored.push((id, j.values.clone())),
                }
            }
        }
        self.placements += 1;
        match self.prepared.as_mut().and_then(|p| p.solve(&stored, &self.held)) {
            Some(sol) => {
                let sol = sol.grounded_placements();
                super::super::joints::apply_solution_in_place(&mut self.t, &sol);
                sol
            }
            None => super::super::joints::place_grounded(&mut self.t, &self.held),
        }
    }

    /// Places the mechanism with `values` for the rig's joint values; false where a loop opens or a
    /// joint fails that did not where the design stands.
    pub(crate) fn place(&mut self, values: &[f64]) -> bool {
        let sol = self.solve(values);
        sol.conflicts.iter().all(|c| self.open.0.contains(&c.0)) && sol.errors.iter().all(|e| self.open.1.contains(&e.0))
    }

    pub(crate) fn frames(&self) -> Option<Vec<Mat>> {
        self.geo.frames(&self.t).ok()
    }

    /// The pair's gap where `frames` has its bodies; `None` where a pair of them is not flat.
    pub(crate) fn gap_here(&self, frames: &[Mat]) -> Option<f64> {
        self.bodies.iter().try_fold(f64::INFINITY, |least, b| Some(least.min(self.geo.flat_gap(*b, frames)?)))
    }

    /// The nearest pieces of the pair where `frames` has its bodies: which pair of bodies, and the
    /// first touch ([`ContactGeometry::touches`]).
    pub(crate) fn touch_here(&self, frames: &[Mat]) -> Option<(usize, Touch)> {
        let mut best: Option<(f64, usize, Touch)> = None;
        for (k, b) in self.bodies.iter().enumerate() {
            let Some((gap, touches)) = self.geo.touches(*b, frames) else { continue };
            if let Some(t) = touches.first()
                && best.as_ref().is_none_or(|x| gap < x.0)
            {
                best = Some((gap, k, *t));
            }
        }
        best.map(|(_, k, t)| (k, t))
    }

    /// The pair's gap at `values`; `None` where it can't be measured (not flat there).
    pub(crate) fn gap_at(&mut self, values: &[f64]) -> Option<At> {
        if !self.place(values) {
            return Some(At::Blocked);
        }
        let gap = self.gap_here(&self.frames()?)?;
        Some(if gap > 0.0 { At::Clear(gap) } else { At::Blocked })
    }

    /// Whether the full overlap check of the pair finds them clear where the rig stands.
    pub(crate) fn clear_here(&self) -> bool {
        self.geo.overlaps(&self.t, &mut Spent::default(), true).is_ok_and(|o| o.is_empty())
    }

    /// Where body `b` of the pair's first pair of bodies is in body `a`'s frame, where `frames` has them.
    fn relative(&self, frames: &[Mat]) -> Option<Mat> {
        let (a, b) = *self.bodies.first()?;
        Some(mat_mul(&mat_inverse(frames.get(a)?)?, frames.get(b)?))
    }

    /// The furthest a point of the pair moves against the other between two placements.
    fn travel(&self, from: &[Mat], to: &[Mat]) -> Option<f64> {
        self.bodies.iter().try_fold(0.0_f64, |most, b| Some(most.max(self.geo.relative_travel(*b, from, to)?)))
    }
}

/// The joint values a curve runs in, scaled to mm of how far they move the pair, and its gap.
#[derive(Clone, Copy, Debug)]
struct Scaled {
    scale: [f64; 2],
    target: f64,
}

impl Scaled {
    fn raw(&self, x: [f64; 2]) -> [f64; 2] {
        [x[0] / self.scale[0], x[1] / self.scale[1]]
    }

    fn scaled(&self, at: [f64; 2]) -> [f64; 2] {
        [at[0] * self.scale[0], at[1] * self.scale[1]]
    }
}

fn add(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

fn sub(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] - b[0], a[1] - b[1]]
}

fn mul(a: [f64; 2], k: f64) -> [f64; 2] {
    [a[0] * k, a[1] * k]
}

fn dot(a: [f64; 2], b: [f64; 2]) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

fn norm(a: [f64; 2]) -> f64 {
    a[0].det_hypot(a[1])
}

/// A root found on a line: where (along it), its gap less the target, the placements it took, and the
/// ends of the last bracket round it (below the target or blocked; above it).
#[derive(Clone, Copy, Debug)]
struct Root {
    at: f64,
    off: f64,
    below: Option<f64>,
    above: Option<f64>,
}

/// Where `eval` (the gap less the target at a place along a line; `Some(None)` where blocked, `None`
/// where it can't be measured) is within `tol` of 0, from `start`, the gap rising at about `slope` the
/// way the line runs, within `reach` of `start`, in at most `budget` evaluations. A start that is blocked
/// steps out the way the gap rises, twice as far each time, until it is clear; then secant steps, kept
/// within the bracket found, halving it where they are not. `known`: a bracket to start in.
fn find_root(
    eval: &mut dyn FnMut(f64) -> Option<Option<f64>>,
    start: f64,
    slope: f64,
    reach: f64,
    tol: f64,
    budget: usize,
    known: Option<((f64, Option<f64>), (f64, f64))>,
) -> Option<Root> {
    let mut slope = if slope.is_finite() && slope > 0.0 { slope } else { 1.0 };
    let (mut below, mut above): (Option<(f64, Option<f64>)>, Option<(f64, f64)>) = match known {
        Some((b, a)) => (Some(b), Some(a)),
        None => (None, None),
    };
    let mut last: Option<(f64, f64)> = None;
    let mut out = 0.0_f64;
    let mut x = start;
    for _ in 0..budget {
        if (x - start).abs() > reach {
            return None;
        }
        let f = eval(x)?;
        match f {
            Some(f) => {
                if f.abs() <= tol {
                    return Some(Root { at: x, off: f, below: below.map(|b| b.0), above: above.map(|a| a.0) });
                }
                if let Some((lx, lf)) = last
                    && x != lx
                {
                    let s = (f - lf) / (x - lx);
                    if s.is_finite() && s > 0.0 {
                        slope = s;
                    }
                }
                last = Some((x, f));
                if f > 0.0 {
                    if above.is_none_or(|a| (a.0 - x).abs() > 0.0) {
                        above = Some((x, f));
                    }
                } else {
                    below = Some((x, Some(f)));
                }
            }
            None => below = Some((x, None)),
        }
        x = match (below, above) {
            (Some((b, fb)), Some((a, fa))) => {
                let (lo, hi) = (a.min(b), a.max(b));
                let newton = match (f, fb) {
                    (Some(f), _) => x - f / slope,
                    (None, Some(fb)) => b - fb * (a - b) / (fa - fb),
                    (None, None) => a - fa / slope,
                };
                let margin = 1e-3 * (hi - lo);
                if newton > lo + margin && newton < hi - margin { newton } else { 0.5 * (lo + hi) }
            }
            _ => match f {
                Some(f) => x - f / slope,
                None => {
                    out = if out == 0.0 { (tol.max(1e-12) / slope * 1e3).max(1e-4) } else { 2.0 * out };
                    x + out
                }
            },
        };
        if let (Some((b, _)), Some((a, _))) = (below, above)
            && (a - b).abs() <= 1e-15 * (1.0 + a.abs())
        {
            break;
        }
    }
    None
}

/// The pieces of the two outlines that touch on a stretch of a curve.
#[derive(Clone, Debug)]
pub(crate) struct PieceInfo {
    /// Which of the pair's pairs of bodies, and those bodies by name.
    pub(crate) body_pair: usize,
    pub(crate) bodies: (BodyName, BodyName),
    pub(crate) key: TouchKey,
    /// The touch where the piece was first met: its features, in each body's own frame.
    pub(crate) touch: Touch,
}

impl PieceInfo {
    /// What each feature is: `edge`, `arc`, `concave`, `corner` or `cap`.
    pub(crate) fn kinds(&self) -> (&'static str, &'static str) {
        (kind(&self.touch.a.shape), kind(&self.touch.b.shape))
    }
}

pub(crate) fn kind(s: &Shape) -> &'static str {
    match s {
        Shape::Edge { .. } => "edge",
        Shape::Arc { convex: true, .. } => "arc",
        Shape::Arc { convex: false, .. } => "concave",
        Shape::Corner { .. } => "corner",
        Shape::Cap => "cap",
    }
}

fn piece_of(rig: &Rig, pieces: &mut Vec<PieceInfo>, k: usize, touch: &Touch) -> Option<u32> {
    if let Some(i) = pieces.iter().position(|p| p.body_pair == k && p.key == touch.key) {
        return u32::try_from(i).ok();
    }
    let (a, b) = *rig.bodies.get(k)?;
    pieces.push(PieceInfo { body_pair: k, bodies: (rig.geo.body_name(a)?, rig.geo.body_name(b)?), key: touch.key, touch: *touch });
    u32::try_from(pieces.len() - 1).ok()
}

/// A node of a curve: on it, with which way the gap grows there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Node {
    /// The two joint values (rad or mm).
    pub(crate) at: [f64; 2],
    /// The unit normal, the way the gap grows, in scaled coordinates.
    pub(crate) normal: [f64; 2],
    /// How fast the gap grows that way (mm per scaled mm).
    pub(crate) slope: f64,
    /// Which pieces touch ([`Curve::pieces`]).
    pub(crate) piece: u32,
    /// This node ends its piece, and the next starts another a hair away (a knot): nothing lies between.
    pub(crate) knot: bool,
}

impl Node {
    /// The direction the curve runs forward (scaled): with the clear side on its left.
    fn tangent(&self) -> [f64; 2] {
        [self.normal[1], -self.normal[0]]
    }
}

/// The cubic Hermite between two nodes, at `u` in 0..1: the place (scaled) and its rate in `u`.
fn hermite(sc: &Scaled, a: &Node, b: &Node, u: f64) -> ([f64; 2], [f64; 2]) {
    let (pa, pb) = (sc.scaled(a.at), sc.scaled(b.at));
    let l = norm(sub(pb, pa));
    let (ta, tb) = (mul(a.tangent(), l), mul(b.tangent(), l));
    let (u2, u3) = (u * u, u * u * u);
    let (h00, h10, h01, h11) = (2.0 * u3 - 3.0 * u2 + 1.0, u3 - 2.0 * u2 + u, -2.0 * u3 + 3.0 * u2, u3 - u2);
    let (d00, d10, d01, d11) = (6.0 * u2 - 6.0 * u, 3.0 * u2 - 4.0 * u + 1.0, -6.0 * u2 + 6.0 * u, 3.0 * u2 - 2.0 * u);
    let at = add(add(mul(pa, h00), mul(ta, h10)), add(mul(pb, h01), mul(tb, h11)));
    let rate = add(add(mul(pa, d00), mul(ta, d10)), add(mul(pb, d01), mul(tb, d11)));
    (at, rate)
}

/// Where the gap is the target on the line from `from` along the unit `dir` (scaled), the gap rising
/// at about `slope` along it, within `reach`.
fn root_on_line(
    rig: &mut Rig,
    sc: &Scaled,
    from: [f64; 2],
    dir: [f64; 2],
    slope: f64,
    reach: f64,
    tol: f64,
    budget: usize,
) -> Option<([f64; 2], f64)> {
    let mut eval = |s: f64| match rig.gap_at(&sc.raw(add(from, mul(dir, s))))? {
        At::Clear(g) => Some(Some(g - sc.target)),
        At::Blocked => Some(None),
    };
    let root = find_root(&mut eval, 0.0, slope, reach, tol, budget, None)?;
    Some((add(from, mul(dir, root.at)), root.off + sc.target))
}

/// The node at `x` (scaled), on the curve: which pieces touch, and the normal from the rate of their
/// carriers' gap ([`ContactGeometry::carrier_gap`]; the gap itself where they have none).
fn node_at(rig: &mut Rig, sc: &Scaled, pieces: &mut Vec<PieceInfo>, x: [f64; 2]) -> Option<Node> {
    let at = sc.raw(x);
    if !rig.place(&at) {
        return None;
    }
    let (k, touch) = rig.touch_here(&rig.frames()?)?;
    let piece = piece_of(rig, pieces, k, &touch)?;
    let bodies = *rig.bodies.get(k)?;
    let mut rate = [0.0; 2];
    for (i, r) in rate.iter_mut().enumerate() {
        let mut ends = [0.0; 2];
        for (end, side) in ends.iter_mut().zip([1.0, -1.0]) {
            let mut y = x;
            y[i] += side * DIFF;
            if !rig.place(&sc.raw(y)) {
                return None;
            }
            let frames = rig.frames()?;
            *end = rig.geo.carrier_gap(bodies, &frames, &touch.key).or_else(|| rig.gap_here(&frames))?;
        }
        *r = (ends[0] - ends[1]) / (2.0 * DIFF);
    }
    let slope = norm(rate);
    (slope > 1e-9).then(|| Node { at, normal: mul(rate, 1.0 / slope), slope, piece, knot: false })
}

/// Which pieces touch at `x` (scaled).
fn piece_at(rig: &mut Rig, sc: &Scaled, pieces: &mut Vec<PieceInfo>, x: [f64; 2]) -> Option<u32> {
    if !rig.place(&sc.raw(x)) {
        return None;
    }
    let (k, touch) = rig.touch_here(&rig.frames()?)?;
    piece_of(rig, pieces, k, &touch)
}

/// How far from the target the gap is at the middle of the cubic between two nodes (infinite where
/// the two are blocked there).
fn middle_off(rig: &mut Rig, sc: &Scaled, a: &Node, b: &Node) -> f64 {
    match rig.gap_at(&sc.raw(hermite(sc, a, b, 0.5).0)) {
        Some(At::Clear(g)) => (g - sc.target).abs(),
        _ => f64::INFINITY,
    }
}

/// The nodes to put between `a` and `b` (in the curve's order, of one piece) for the cubics between
/// them to keep within `tol` of the target at their middles: none where the cubic between the two
/// does. With how far off that one was. `None` where halving `depth` times does not do.
fn fill(rig: &mut Rig, sc: &Scaled, pieces: &mut Vec<PieceInfo>, a: &Node, b: &Node, tol: f64, depth: usize) -> Option<(Vec<Node>, f64)> {
    let off = middle_off(rig, sc, a, b);
    if off <= tol {
        return Some((Vec::new(), off));
    }
    if depth == 0 {
        return None;
    }
    let (m, rate) = hermite(sc, a, b, 0.5);
    let along = norm(rate);
    if along.is_nan() || along <= 0.0 {
        return None;
    }
    let normal = [-rate[1] / along, rate[0] / along];
    let chord = norm(sub(sc.scaled(b.at), sc.scaled(a.at)));
    let (x, _) = root_on_line(rig, sc, m, normal, 0.5 * (a.slope + b.slope), 0.25 * chord, NODE_TOL, TRIES)?;
    let mid = node_at(rig, sc, pieces, x)?;
    if mid.piece != a.piece || dot(mid.tangent(), a.tangent()) < MAX_TURN || dot(mid.tangent(), b.tangent()) < MAX_TURN {
        return None;
    }
    let (mut nodes, _) = fill(rig, sc, pieces, a, &mid, tol, depth - 1)?;
    nodes.push(mid);
    nodes.extend(fill(rig, sc, pieces, &mid, b, tol, depth - 1)?.0);
    Some((nodes, off))
}

/// Which way a curve is extended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Dir {
    Back,
    Forward,
}

impl Dir {
    fn index(self) -> usize {
        match self {
            Dir::Back => 0,
            Dir::Forward => 1,
        }
    }

    pub(crate) fn sign(self) -> f64 {
        match self {
            Dir::Back => -1.0,
            Dir::Forward => 1.0,
        }
    }

    fn other(self) -> Dir {
        match self {
            Dir::Back => Dir::Forward,
            Dir::Forward => Dir::Back,
        }
    }
}

/// How an end of a curve stands.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum End {
    /// It can be extended.
    Open,
    /// At a limit of one of its values (0: p, 1: q) as it was when it got there: extended again
    /// where the limit has moved on.
    Limit { coord: usize, value: f64 },
    /// No step, however short, finds the curve again.
    Lost,
}

/// Which value a look-up holds: p or q, at a value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Fix {
    P(f64),
    Q(f64),
}

impl Fix {
    fn coord(self) -> usize {
        match self {
            Fix::P(_) => 0,
            Fix::Q(_) => 1,
        }
    }

    fn value(self) -> f64 {
        match self {
            Fix::P(v) | Fix::Q(v) => v,
        }
    }
}

/// A place on a curve: the segment from the node with stable index `seg` to the next, and how far
/// along it (0..1). Stable indices do not change as the curve grows at either end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Where {
    pub(crate) seg: i64,
    pub(crate) u: f64,
}

/// The curve's slope at a place, the finite one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Slope {
    DqDp(f64),
    DpDq(f64),
}

/// What stopped an [`Curve::advance`] short of the value asked for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Clip {
    /// The pieces that touch change there.
    Knot,
    /// The curve is built no further.
    End,
    /// A limit of value 0 (p) or 1 (q).
    Limit(usize),
    /// The value held turns back there.
    Fold,
    /// Once round a closed curve without meeting it.
    NotOnCurve,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Advanced {
    pub(crate) to: Where,
    pub(crate) at: [f64; 2],
    pub(crate) clip: Option<Clip>,
}

/// A place on the curve found by placing the mechanism.
#[derive(Clone, Debug)]
pub(crate) struct Settled {
    pub(crate) at: [f64; 2],
    pub(crate) gap: f64,
    /// Placements it took (not counting laying the rig out).
    pub(crate) placements: usize,
    /// Whether the pair's overlap check finds the two clear there.
    pub(crate) clear: bool,
    /// The pieces that touch there, by [`PieceInfo::kinds`].
    pub(crate) kinds: Option<(&'static str, &'static str)>,
}

/// Why a settle did not settle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NoSettle {
    /// The design can't be set up for it.
    Uncovered(Uncovered),
    /// The curve runs along the line the other value is moved on there: hold that one instead.
    AlongTheLine,
    /// No place at the target gap on that line near the guess within its placements.
    NoRoot,
}

/// How far a curve is built one way.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Built {
    pub(crate) nodes: usize,
    /// Along the curve from its start (scaled mm).
    pub(crate) length: f64,
    pub(crate) end: End,
    pub(crate) tip: [f64; 2],
    pub(crate) closed: bool,
}

/// What an [`Curve::extend`] did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Extended {
    pub(crate) added: usize,
    pub(crate) placements: usize,
    pub(crate) end: End,
    pub(crate) closed: bool,
}

/// The curve of a pair in two joint values.
#[derive(Clone, Debug)]
pub(crate) struct Curve {
    pub(crate) pair: Pair,
    pub(crate) coords: [Coord; 2],
    /// mm the pair moves per unit of each value.
    pub(crate) scale: [f64; 2],
    pub(crate) target: f64,
    /// In the curve's order; the segment from the last to the first too when `closed`.
    pub(crate) nodes: VecDeque<Node>,
    /// How many nodes were put in front of the first: a node's stable index is its place less this.
    front: usize,
    pub(crate) pieces: Vec<PieceInfo>,
    pub(crate) ends: [End; 2],
    pub(crate) closed: bool,
    /// Per value, a turn (2π) where it is an angle: values a turn apart are the same place.
    pub(crate) periods: [Option<f64>; 2],
    /// Where the curve is closed, what follows its last node: its first, moved on by this (whole
    /// turns of an angle, where the loop goes round with it; 0 where it closes on itself).
    pub(crate) wrap: [f64; 2],
    /// The next step each way (scaled mm).
    steps: [f64; 2],
    /// Placements it took so far.
    pub(crate) placements: usize,
}

/// What a step of a trace did.
enum Stepped {
    Added,
    Closed,
    Ended,
}

impl Curve {
    /// The curve of `pair` in `coords` (moving the pair `scale` mm per unit), from the place at the
    /// target gap nearest the values `at`, across the curve.
    pub(crate) fn start(s: &Session, pair: &Pair, coords: [Coord; 2], scale: [f64; 2], at: [f64; 2]) -> Result<Curve, Uncovered> {
        Self::start_in(s, pair, coords, scale, at, None)
    }

    /// [`Curve::start`] with the design's contact geometry made already ([`Rig::new_in`]).
    pub(super) fn start_in(
        s: &Session,
        pair: &Pair,
        coords: [Coord; 2],
        scale: [f64; 2],
        at: [f64; 2],
        all: Option<&ContactGeometry>,
    ) -> Result<Curve, Uncovered> {
        let ground = Ground::of(s);
        let mut rig = Rig::new_in(&ground, s, pair, &coords, all)?;
        let sc = Scaled { scale, target: rig.target };
        match rig.gap_at(&at) {
            Some(At::Clear(_)) => {}
            Some(At::Blocked) => return Err(Uncovered::Overlapping),
            None => return Err(Uncovered::NotFlat),
        }
        let mut pieces = Vec::new();
        let x0 = sc.scaled(at);
        let here = node_at(&mut rig, &sc, &mut pieces, x0).ok_or(Uncovered::Singular)?;
        let (x, _) = root_on_line(&mut rig, &sc, x0, here.normal, here.slope, SEED_REACH, NODE_TOL, 60).ok_or(Uncovered::NoTouch)?;
        pieces.clear();
        let seed = node_at(&mut rig, &sc, &mut pieces, x).ok_or(Uncovered::Singular)?;
        let periods = coords.map(|(id, i)| s.doc.assembly.joints.iter().find(|j| j.id == id).is_some_and(|j| j.kind.is_angle(i)).then_some(2.0 * PI));
        Ok(Curve {
            pair: pair.clone(),
            coords,
            scale,
            target: rig.target,
            nodes: VecDeque::from([seed]),
            front: 0,
            pieces,
            ends: [End::Open; 2],
            closed: false,
            periods,
            wrap: [0.0; 2],
            steps: [FIRST_STEP; 2],
            placements: rig.placements,
        })
    }

    fn scaled(&self) -> Scaled {
        Scaled { scale: self.scale, target: self.target }
    }

    fn tip(&self, dir: Dir) -> Option<&Node> {
        match dir {
            Dir::Back => self.nodes.front(),
            Dir::Forward => self.nodes.back(),
        }
    }

    /// The segments: one fewer than the nodes, or as many when closed.
    pub(crate) fn segments(&self) -> usize {
        if self.closed { self.nodes.len() } else { self.nodes.len().saturating_sub(1) }
    }

    /// The node with stable index `i` (the start is 0, those built back from it negative).
    pub(crate) fn node(&self, i: i64) -> Option<&Node> {
        self.nodes.get(usize::try_from(i + self.front as i64).ok()?)
    }

    /// The stable indices of the first and the last node.
    pub(crate) fn span(&self) -> (i64, i64) {
        (self.stable(0), self.stable(self.nodes.len().saturating_sub(1)))
    }

    fn stable(&self, i: usize) -> i64 {
        i as i64 - self.front as i64
    }

    fn index(&self, seg: i64) -> Option<usize> {
        usize::try_from(seg + self.front as i64).ok().filter(|i| *i < self.segments())
    }

    /// The two nodes of segment `i` (an index into `nodes`): the closing one, from the last node to
    /// the first, has the first moved on by [`Curve::wrap`].
    fn ends_of(&self, i: usize) -> Option<(Node, Node)> {
        let n = self.nodes.len();
        let a = *self.nodes.get(i)?;
        let mut b = *self.nodes.get((i + 1) % n.max(1))?;
        if i + 1 == n {
            b.at = add(b.at, self.wrap);
        }
        Some((a, b))
    }

    /// The whole turns of the curve's angles to add to `at` to bring it nearest `near`.
    fn turns_toward(&self, at: [f64; 2], near: [f64; 2]) -> [f64; 2] {
        let mut out = at;
        for (k, p) in self.periods.iter().enumerate() {
            if let Some(p) = p {
                out[k] += p * ((near[k] - at[k]) / p).round();
            }
        }
        out
    }

    /// Bytes it takes.
    pub(crate) fn bytes(&self) -> usize {
        std::mem::size_of::<Curve>() + self.nodes.len() * std::mem::size_of::<Node>() + self.pieces.len() * std::mem::size_of::<PieceInfo>()
    }

    /// Extends the curve `dir` by up to `nodes` nodes (more where a knot puts two, or a step puts some
    /// between), with the mechanism as `s` has it, the joints' limits as they are now.
    pub(crate) fn extend(&mut self, s: &Session, dir: Dir, nodes: usize) -> Result<Extended, Uncovered> {
        let ground = Ground::of(s);
        let mut rig = Rig::new(&ground, s, &self.pair, &self.coords)?;
        Ok(self.extend_in(&mut rig, &limits_of(&s.doc, &self.coords), dir, nodes))
    }

    /// A rig for this curve's pair and values, laid out from `ground` ([`Ground::of`] the session
    /// as it stands): what [`Curve::extend_in`] and [`Curve::settle_in`] place.
    pub(crate) fn rig<'a>(&self, ground: &'a Ground, s: &Session) -> Result<Rig<'a>, Uncovered> {
        Rig::new(ground, s, &self.pair, &self.coords)
    }

    /// [`Curve::extend`] on a rig laid out already ([`Curve::rig`]), the joints' limits `limits`.
    pub(crate) fn extend_in(&mut self, rig: &mut Rig, limits: &[Option<(f64, f64)>; 2], dir: Dir, nodes: usize) -> Extended {
        self.extend_by(rig, limits, dir, nodes, usize::MAX)
    }

    /// [`Curve::extend_in`], no further step taken once it has made `placements` placements (the step
    /// that passes them is finished).
    pub(crate) fn extend_by(&mut self, rig: &mut Rig, limits: &[Option<(f64, f64)>; 2], dir: Dir, nodes: usize, placements: usize) -> Extended {
        let limits = *limits;
        let sc = self.scaled();
        // A limit that stopped it has moved on past its end: it goes on.
        if let (End::Limit { coord, .. }, Some(tip)) = (self.ends[dir.index()], self.tip(dir)) {
            let v = tip.at[coord];
            if limits[coord].is_none_or(|(lo, hi)| v > lo && v < hi) {
                self.ends[dir.index()] = End::Open;
            }
        }
        let (n0, p0) = (self.nodes.len(), rig.placements);
        while self.nodes.len() < n0 + nodes
            && self.ends[dir.index()] == End::Open
            && !self.closed
            && self.nodes.len() < MAX_NODES
            && rig.placements - p0 < placements
        {
            match self.step(rig, &sc, dir, &limits) {
                Stepped::Added => {}
                Stepped::Closed | Stepped::Ended => break,
            }
        }
        let placements = rig.placements - p0;
        self.placements += placements;
        Extended { added: self.nodes.len() - n0, placements, end: self.ends[dir.index()], closed: self.closed }
    }

    /// Puts `between` (in the curve's order) and then `last` at the `dir` end.
    fn push(&mut self, dir: Dir, between: Vec<Node>, last: Node) {
        match dir {
            Dir::Forward => {
                self.nodes.extend(between);
                self.nodes.push_back(last);
            }
            Dir::Back => {
                // In the curve's order the new nodes come first: `last`, then `between`.
                for n in between.into_iter().rev() {
                    self.nodes.push_front(n);
                    self.front += 1;
                }
                self.nodes.push_front(last);
                self.front += 1;
            }
        }
    }

    /// One step of a trace `dir`.
    fn step(&mut self, rig: &mut Rig, sc: &Scaled, dir: Dir, limits: &[Option<(f64, f64)>; 2]) -> Stepped {
        let d = dir.index();
        let Some(tip) = self.tip(dir).copied() else { return Stepped::Ended };
        let t = mul(tip.tangent(), dir.sign());
        let p0 = sc.scaled(tip.at);
        let mut h = self.steps[d];
        // Round to where it started: the other end just ahead, or a whole turn of an angle on from it.
        if self.nodes.len() >= 3
            && let Some(other) = self.tip(dir.other()).copied()
        {
            let ahead = Node { at: self.turns_toward(other.at, tip.at), ..other };
            let to = sub(sc.scaled(ahead.at), p0);
            let apart = norm(to);
            if other.piece == tip.piece && apart <= 1.5 * h && dot(to, t) > 0.7 * apart {
                // From the last node to the first, moved on to follow it.
                let (a, b, wrap) = match dir {
                    Dir::Forward => (tip, ahead, sub(ahead.at, other.at)),
                    Dir::Back => {
                        let wrap = sub(other.at, ahead.at);
                        (other, Node { at: add(tip.at, wrap), ..tip }, wrap)
                    }
                };
                if let Some((between, _)) = fill(rig, sc, &mut self.pieces, &a, &b, PREDICT_BANDS * sc.target / TARGET_BANDS, SPLITS) {
                    // Between the last node and the first, in the curve's order.
                    self.nodes.extend(between);
                    self.closed = true;
                    self.wrap = wrap;
                    return Stepped::Closed;
                }
            }
        }
        let tol = PREDICT_BANDS * sc.target / TARGET_BANDS;
        for _ in 0..TRIES {
            if h < MIN_STEP {
                self.ends[d] = End::Lost;
                return Stepped::Ended;
            }
            let ahead = add(p0, mul(t, h));
            // A limit on the way: the curve where it meets it, the last node of this end.
            if let Some((c, value, part)) = limit_crossed(sc, p0, ahead, limits) {
                if part * h < MIN_STEP {
                    self.ends[d] = End::Limit { coord: c, value };
                    return Stepped::Ended;
                }
                if let Some(node) = limit_node(rig, sc, &mut self.pieces, &tip, add(p0, mul(t, part * h)), c, value, h)
                    && node.piece == tip.piece
                {
                    let (a, b) = if dir == Dir::Forward { (tip, node) } else { (node, tip) };
                    if let Some((between, _)) = fill(rig, sc, &mut self.pieces, &a, &b, tol, SPLITS) {
                        self.push(dir, between, node);
                        self.ends[d] = End::Limit { coord: c, value };
                        return Stepped::Added;
                    }
                }
                h *= 0.5 * part;
                continue;
            }
            let Some((x, _)) = root_on_line(rig, sc, ahead, tip.normal, tip.slope, 0.5 * h, NODE_TOL, TRIES) else {
                h *= 0.5;
                continue;
            };
            let Some(new) = node_at(rig, sc, &mut self.pieces, x) else {
                h *= 0.5;
                continue;
            };
            if new.piece == tip.piece {
                if dot(new.tangent(), tip.tangent()) < MAX_TURN {
                    h *= 0.5;
                    continue;
                }
                let (a, b) = if dir == Dir::Forward { (tip, new) } else { (new, tip) };
                let Some((between, off)) = fill(rig, sc, &mut self.pieces, &a, &b, tol, SPLITS) else {
                    h *= 0.5;
                    continue;
                };
                // The next step: as long as keeps the middle within the bound (the error of a cubic goes
                // as the fourth power of its length), halved for every node put between.
                let next = if between.is_empty() {
                    h * (0.8 * (tol / off.max(1e-300)).det_powf(0.25)).clamp(0.5, 2.0)
                } else {
                    h / (between.len() + 1) as f64
                };
                self.steps[d] = next.clamp(MIN_STEP, MAX_STEP);
                self.push(dir, between, new);
                return Stepped::Added;
            }
            // The pieces change on the way: where, to a hair.
            let Some((end, start, at_tip)) = knot(rig, sc, &mut self.pieces, &tip, t, h) else {
                h *= 0.5;
                continue;
            };
            let between = if at_tip {
                Vec::new()
            } else {
                let (a, b) = if dir == Dir::Forward { (tip, end) } else { (end, tip) };
                match fill(rig, sc, &mut self.pieces, &a, &b, tol, SPLITS) {
                    Some((between, _)) => between,
                    None => {
                        h *= 0.5;
                        continue;
                    }
                }
            };
            match dir {
                Dir::Forward => {
                    if at_tip {
                        if let Some(last) = self.nodes.back_mut() {
                            last.knot = true;
                        }
                    } else {
                        self.push(dir, between, Node { knot: true, ..end });
                    }
                    self.push(dir, Vec::new(), start);
                }
                Dir::Back => {
                    if !at_tip {
                        self.push(dir, between, end);
                    }
                    self.push(dir, Vec::new(), Node { knot: true, ..start });
                }
            }
            self.steps[d] = self.steps[d].min(h);
            return Stepped::Added;
        }
        self.ends[d] = End::Lost;
        Stepped::Ended
    }

    /// How far it is built `dir`.
    pub(crate) fn built(&self, dir: Dir) -> Built {
        let sc = self.scaled();
        let mut length = 0.0;
        let nodes: Vec<&Node> = match dir {
            Dir::Forward => self.nodes.iter().skip(self.front).collect(),
            Dir::Back => self.nodes.iter().take(self.front + 1).rev().collect(),
        };
        for w in nodes.windows(2) {
            if let [a, b] = w {
                length += norm(sub(sc.scaled(b.at), sc.scaled(a.at)));
            }
        }
        let tip = nodes.last().map_or([f64::NAN; 2], |n| n.at);
        Built { nodes: nodes.len().saturating_sub(1), length, end: self.ends[dir.index()], tip, closed: self.closed }
    }

    /// The place on the curve nearest the values `at`, and how far it is (scaled mm). An angle a whole
    /// number of turns away is the same place.
    pub(crate) fn locate(&self, at: [f64; 2]) -> Option<(Where, f64)> {
        let sc = self.scaled();
        // The segments by how near they can come (the cubic keeps within its chord's length of its
        // ends), nearest first: the rest are not looked at once one is nearer than they can come.
        let mut order: Vec<(f64, usize, [f64; 2])> = Vec::with_capacity(self.segments());
        for i in 0..self.segments() {
            let (a, b) = self.ends_of(i)?;
            let x = sc.scaled(self.turns_toward(at, a.at));
            let (pa, pb) = (sc.scaled(a.at), sc.scaled(b.at));
            let chord = norm(sub(pb, pa));
            order.push((norm(sub(x, pa)).min(norm(sub(x, pb))) - chord, i, x));
        }
        order.sort_unstable_by(|p, q| p.0.total_cmp(&q.0));
        let mut best: Option<(usize, f64, f64)> = None;
        for (near, i, x) in order {
            if best.is_some_and(|(_, _, d)| near > d) {
                break;
            }
            let (a, b) = self.ends_of(i)?;
            let at_u = |u: f64| norm(sub(hermite(&sc, &a, &b, u).0, x));
            let mut u_best = 0.0;
            let mut d_best = f64::INFINITY;
            for k in 0..=8 {
                let u = f64::from(k) / 8.0;
                let d = at_u(u);
                if d < d_best {
                    (u_best, d_best) = (u, d);
                }
            }
            if !a.knot {
                let (mut lo, mut hi) = ((u_best - 0.125).max(0.0), (u_best + 0.125).min(1.0));
                for _ in 0..60 {
                    let (m1, m2) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
                    if at_u(m1) < at_u(m2) {
                        hi = m2;
                    } else {
                        lo = m1;
                    }
                }
                let u = 0.5 * (lo + hi);
                let d = at_u(u);
                if d < d_best {
                    (u_best, d_best) = (u, d);
                }
            }
            if best.is_none_or(|(_, _, d)| d_best < d) {
                best = Some((i, u_best, d_best));
            }
        }
        best.map(|(i, u, d)| (Where { seg: self.stable(i), u }, d))
    }

    /// How far (scaled mm) the values `at` are from the curve, or from its start where it has no
    /// segment yet.
    pub(crate) fn near(&self, at: [f64; 2]) -> f64 {
        let sc = self.scaled();
        let start = self.nodes.front().map_or(f64::INFINITY, |n| norm(sub(sc.scaled(n.at), sc.scaled(self.turns_toward(at, n.at)))));
        self.locate(at).map_or(start, |(_, d)| d.min(start))
    }

    fn segment(&self, w: Where) -> Option<(Node, Node)> {
        self.ends_of(self.index(w.seg)?)
    }

    /// The values at a place.
    pub(crate) fn point(&self, w: Where) -> Option<[f64; 2]> {
        let sc = self.scaled();
        let (a, b) = self.segment(w)?;
        Some(sc.raw(hermite(&sc, &a, &b, w.u).0))
    }

    /// The unit direction the curve runs forward at a place (scaled), and its normal toward the
    /// clear side.
    fn frame_at(&self, w: Where) -> Option<([f64; 2], [f64; 2])> {
        let sc = self.scaled();
        let (a, b) = self.segment(w)?;
        let rate = hermite(&sc, &a, &b, w.u).1;
        let l = norm(rate);
        let t = if l > 0.0 { mul(rate, 1.0 / l) } else { a.tangent() };
        Some((t, [-t[1], t[0]]))
    }

    /// The direction the curve runs forward at a place, in the values' own units (dp, dq).
    pub(crate) fn tangent(&self, w: Where) -> Option<[f64; 2]> {
        let (t, _) = self.frame_at(w)?;
        Some([t[0] / self.scale[0], t[1] / self.scale[1]])
    }

    /// The finite one of dq/dp and dp/dq at a place.
    pub(crate) fn slope(&self, w: Where) -> Option<Slope> {
        let [dp, dq] = self.tangent(w)?;
        Some(if dp.abs() >= dq.abs() { Slope::DqDp(dq / dp) } else { Slope::DpDq(dp / dq) })
    }

    /// The way the gap grows at a place, in the values' own units (∂gap/∂p, ∂gap/∂q, mm per unit).
    pub(crate) fn clear_side(&self, w: Where) -> Option<[f64; 2]> {
        let (_, n) = self.frame_at(w)?;
        let (a, b) = self.segment(w)?;
        let slope = a.slope + (b.slope - a.slope) * w.u;
        Some([n[0] * slope * self.scale[0], n[1] * slope * self.scale[1]])
    }

    /// The pieces that touch at a place.
    pub(crate) fn piece(&self, w: Where) -> Option<&PieceInfo> {
        let (a, _) = self.segment(w)?;
        self.pieces.get(a.piece as usize)
    }

    /// From `from` along the curve the way the value `want` holds comes nearer, to where it is that
    /// value: or short of it where the pieces that touch change, the curve is built no further, a
    /// limit (as `limits` has them) is met, or the value turns back.
    pub(crate) fn advance(&self, from: Where, want: Fix, limits: &[Option<(f64, f64)>; 2]) -> Option<Advanced> {
        let (c, v) = (want.coord(), want.value());
        let start = self.point(from)?;
        let toward = (v - start[c]).signum();
        if v == start[c] {
            return Some(Advanced { to: from, at: start, clip: None });
        }
        let forward = self.tangent(from)?[c] * toward >= 0.0;
        let sc = self.scaled();
        let n = self.segments();
        let mut i = self.index(from.seg)?;
        let mut u0 = from.u;
        // Round a closed curve past its last node the angles go on by its wrap.
        let mut shift = [0.0; 2];
        let done = |i: usize, u: f64, shift: [f64; 2], clip: Option<Clip>| {
            let to = Where { seg: self.stable(i), u };
            Some(Advanced { to, at: add(self.point(to)?, shift), clip })
        };
        for _ in 0..=n {
            let (a, b) = self.ends_of(i)?;
            if a.knot {
                return done(i, if forward { 0.0 } else { 1.0 }, shift, Some(Clip::Knot));
            }
            let ue = if forward { 1.0 } else { 0.0 };
            let value = |u: f64| add(sc.raw(hermite(&sc, &a, &b, u).0), shift);
            let going = |u: f64| {
                let r = hermite(&sc, &a, &b, u).1;
                r[c] / sc.scale[c] * if forward { 1.0 } else { -1.0 } * toward
            };
            let outside = |p: [f64; 2]| (0..2).find(|k| limits[*k].is_some_and(|(lo, hi)| p[*k] < lo || p[*k] > hi));
            const PARTS: usize = 16;
            let mut prev = u0;
            for k in 1..=PARTS {
                let u = u0 + (ue - u0) * k as f64 / PARTS as f64;
                let p = value(u);
                if let Some(lim) = outside(p) {
                    let (mut lo, mut hi) = (prev, u);
                    for _ in 0..60 {
                        let m = 0.5 * (lo + hi);
                        if outside(value(m)).is_some() { hi = m } else { lo = m }
                    }
                    return done(i, lo, shift, Some(Clip::Limit(lim)));
                }
                if (value(prev)[c] - v) * (p[c] - v) <= 0.0 {
                    let (mut lo, mut hi) = (prev, u);
                    for _ in 0..60 {
                        let m = 0.5 * (lo + hi);
                        if (value(lo)[c] - v) * (value(m)[c] - v) <= 0.0 { hi = m } else { lo = m }
                    }
                    return done(i, 0.5 * (lo + hi), shift, None);
                }
                if going(u) < 0.0 {
                    let (mut lo, mut hi) = (prev, u);
                    for _ in 0..60 {
                        let m = 0.5 * (lo + hi);
                        if going(m) < 0.0 { hi = m } else { lo = m }
                    }
                    return done(i, 0.5 * (lo + hi), shift, Some(Clip::Fold));
                }
                prev = u;
            }
            // On to the next segment.
            if forward {
                if i + 1 >= n && !self.closed {
                    return done(i, 1.0, shift, Some(Clip::End));
                }
                if i + 1 == n {
                    shift = add(shift, self.wrap);
                }
                i = (i + 1) % n;
                u0 = 0.0;
            } else {
                if i == 0 && !self.closed {
                    return done(i, 0.0, shift, Some(Clip::End));
                }
                if i == 0 {
                    shift = sub(shift, self.wrap);
                }
                i = (i + n - 1) % n;
                u0 = 1.0;
            }
        }
        done(i, u0, shift, Some(Clip::NotOnCurve))
    }

    /// From `from` along the curve by `by` (scaled mm along its segments' chords, each segment's own
    /// measure taken in proportion; forward where `by` is positive), with how far it went: or short of it
    /// where the pieces that touch change, the curve is built no further, or a limit (as `limits` has
    /// them) is met. Where neither value is held, the measure goes on through folds; round a closed
    /// curve, the angles go on by its wrap.
    pub(crate) fn walk(&self, from: Where, by: f64, limits: &[Option<(f64, f64)>; 2]) -> Option<(Advanced, f64)> {
        let n = self.segments();
        let mut i = self.index(from.seg)?;
        let forward = by >= 0.0;
        let mut left = by.abs();
        let mut u0 = from.u;
        let mut shift = [0.0; 2];
        let mut went = 0.0;
        let sign = if forward { 1.0 } else { -1.0 };
        let done = |i: usize, u: f64, shift: [f64; 2], clip: Option<Clip>, went: f64| {
            let to = Where { seg: self.stable(i), u };
            Some((Advanced { to, at: add(self.point(to)?, shift), clip }, sign * went))
        };
        let outside = |p: [f64; 2]| (0..2).find(|k| limits[*k].is_some_and(|(lo, hi)| p[*k] < lo || p[*k] > hi));
        let sc = self.scaled();
        for _ in 0..=n {
            let (a, b) = self.ends_of(i)?;
            if a.knot {
                return done(i, if forward { 0.0 } else { 1.0 }, shift, Some(Clip::Knot), went);
            }
            let seg = self.stable(i);
            let value = |u: f64| self.point(Where { seg, u }).map(|p| add(p, shift));
            // The segment's length in the measure: its chord.
            let chord = norm(sub(sc.scaled(b.at), sc.scaled(a.at)));
            let room = chord * if forward { 1.0 - u0 } else { u0 };
            let last = left <= room;
            let ue = if last && chord > 0.0 {
                (u0 + sign * left / chord).clamp(0.0, 1.0)
            } else if last {
                u0
            } else if forward {
                1.0
            } else {
                0.0
            };
            const PARTS: usize = 16;
            let mut prev = u0;
            for k in 1..=PARTS {
                let u = u0 + (ue - u0) * k as f64 / PARTS as f64;
                if let Some(lim) = outside(value(u)?) {
                    let (mut lo, mut hi) = (prev, u);
                    for _ in 0..60 {
                        let m = 0.5 * (lo + hi);
                        if outside(value(m)?).is_some() { hi = m } else { lo = m }
                    }
                    return done(i, lo, shift, Some(Clip::Limit(lim)), went + (lo - u0).abs() * chord);
                }
                prev = u;
            }
            if last {
                return done(i, ue, shift, None, went + left);
            }
            left -= room;
            went += room;
            if forward {
                if i + 1 >= n && !self.closed {
                    return done(i, 1.0, shift, Some(Clip::End), went);
                }
                if i + 1 == n {
                    shift = add(shift, self.wrap);
                }
                i = (i + 1) % n;
                u0 = 0.0;
            } else {
                if i == 0 && !self.closed {
                    return done(i, 0.0, shift, Some(Clip::End), went);
                }
                if i == 0 {
                    shift = sub(shift, self.wrap);
                }
                i = (i + n - 1) % n;
                u0 = 1.0;
            }
        }
        done(i, u0, shift, Some(Clip::NotOnCurve), went)
    }

    /// The place on the curve with `fix`'s value held, the other found by placing the mechanism until
    /// the pair's exact gap is within [`SETTLE_TOL`] of the target, from `guess` (as a look-up predicts
    /// it): moved the way the gap grows where `guess` is blocked. Where the curve runs nearly along the
    /// line the other value is moved on, it is refused: hold that one instead.
    pub(crate) fn settle(&self, s: &Session, fix: Fix, guess: [f64; 2]) -> Result<Settled, NoSettle> {
        self.settle_to(s, fix, guess, None)
    }

    /// [`Curve::settle`] at another gap than the curve's (mm), for comparing with a drive that held one.
    pub(crate) fn settle_to(&self, s: &Session, fix: Fix, guess: [f64; 2], gap: Option<f64>) -> Result<Settled, NoSettle> {
        let ground = Ground::of(s);
        let mut rig = Rig::new(&ground, s, &self.pair, &self.coords).map_err(NoSettle::Uncovered)?;
        self.settle_in(&mut rig, fix, guess, gap)
    }

    /// [`Curve::settle_to`] on a rig laid out already ([`Curve::rig`]): a drag keeps one.
    pub(crate) fn settle_in(&self, rig: &mut Rig, fix: Fix, guess: [f64; 2], gap: Option<f64>) -> Result<Settled, NoSettle> {
        let sc = Scaled { scale: self.scale, target: gap.unwrap_or(self.target) };
        let (c, o) = (fix.coord(), 1 - fix.coord());
        let (w, _) = self.locate(guess).ok_or(NoSettle::NoRoot)?;
        let (_, n) = self.frame_at(w).ok_or(NoSettle::NoRoot)?;
        if n[o].abs() < 0.05 {
            return Err(NoSettle::AlongTheLine);
        }
        let (a, b) = self.segment(w).ok_or(NoSettle::NoRoot)?;
        let slope = (a.slope + (b.slope - a.slope) * w.u) * n[o].abs();
        let mut start = guess;
        start[c] = fix.value();
        let mut dir = [0.0; 2];
        dir[o] = n[o].signum();
        let p0 = rig.placements;
        let (x, gap) = root_on_line(rig, &sc, sc.scaled(start), dir, slope, SEED_REACH, SETTLE_TOL, SETTLE_PLACEMENTS).ok_or(NoSettle::NoRoot)?;
        let placements = rig.placements - p0;
        let at = sc.raw(x);
        // Where it stands now: the last place measured is not always the root.
        rig.place(&at);
        let clear = rig.clear_here();
        let kinds = rig.frames().and_then(|f| rig.touch_here(&f)).map(|(_, t)| (kind(&t.a.shape), kind(&t.b.shape)));
        Ok(Settled { at, gap, placements, clear, kinds })
    }
}

/// The first limit the step from `from` to `to` (scaled) passes: which value, the limit, and the part
/// of the step before it.
fn limit_crossed(sc: &Scaled, from: [f64; 2], to: [f64; 2], limits: &[Option<(f64, f64)>; 2]) -> Option<(usize, f64, f64)> {
    let (a, b) = (sc.raw(from), sc.raw(to));
    let mut first: Option<(usize, f64, f64)> = None;
    for (c, lim) in limits.iter().enumerate() {
        let Some((lo, hi)) = *lim else { continue };
        let value = if b[c] > hi {
            hi
        } else if b[c] < lo {
            lo
        } else {
            continue;
        };
        let part = if b[c] == a[c] { 0.0 } else { ((value - a[c]) / (b[c] - a[c])).clamp(0.0, 1.0) };
        if first.is_none_or(|f| part < f.2) {
            first = Some((c, value, part));
        }
    }
    first
}

/// The curve where value `c` is `value`, near `near` (scaled), found along the other value.
fn limit_node(rig: &mut Rig, sc: &Scaled, pieces: &mut Vec<PieceInfo>, tip: &Node, near: [f64; 2], c: usize, value: f64, h: f64) -> Option<Node> {
    let o = 1 - c;
    if tip.normal[o].abs() < 0.05 {
        return None;
    }
    let mut from = near;
    from[c] = value * sc.scale[c];
    let mut dir = [0.0; 2];
    dir[o] = tip.normal[o].signum();
    let (x, _) = root_on_line(rig, sc, from, dir, tip.slope * tip.normal[o].abs(), h, NODE_TOL, TRIES)?;
    let mut node = node_at(rig, sc, pieces, x)?;
    node.at[c] = value;
    Some(node)
}

/// Where the pieces that touch change between `tip` and a step `h` along `t` from it, to within
/// [`KNOT`]: the last node of `tip`'s piece and the first of the next, and whether the first is `tip`
/// itself (the change is at it).
fn knot(rig: &mut Rig, sc: &Scaled, pieces: &mut Vec<PieceInfo>, tip: &Node, t: [f64; 2], h: f64) -> Option<(Node, Node, bool)> {
    let p0 = sc.scaled(tip.at);
    let (mut lo, mut hi) = (0.0, 1.0);
    let (mut lo_x, mut hi_x) = (p0, None);
    while (hi - lo) * h > KNOT {
        let mid = 0.5 * (lo + hi);
        let (x, _) = root_on_line(rig, sc, add(p0, mul(t, mid * h)), tip.normal, tip.slope, 0.5 * h, NODE_TOL, TRIES)?;
        if piece_at(rig, sc, pieces, x)? == tip.piece {
            (lo, lo_x) = (mid, x);
        } else {
            (hi, hi_x) = (mid, Some(x));
        }
    }
    let start = match hi_x {
        Some(x) => node_at(rig, sc, pieces, x)?,
        None => {
            let (x, _) = root_on_line(rig, sc, add(p0, mul(t, h)), tip.normal, tip.slope, 0.5 * h, NODE_TOL, TRIES)?;
            node_at(rig, sc, pieces, x)?
        }
    };
    if start.piece == tip.piece {
        return None;
    }
    if lo == 0.0 {
        return Some((*tip, start, true));
    }
    let end = node_at(rig, sc, pieces, lo_x)?;
    (end.piece == tip.piece).then_some((end, start, false))
}

/// The limits of `coords` in `doc`.
pub(crate) fn limits_of(doc: &Document, coords: &[Coord; 2]) -> [Option<(f64, f64)>; 2] {
    coords.map(|(id, i)| {
        let j = doc.assembly.joints.iter().find(|j| j.id == id)?;
        let (lo, hi) = (*j.limits.get(i)?)?;
        Some((lo.min(hi), lo.max(hi)))
    })
}

/// The joint values of the design that move on their own, in the order of its joints: each value of
/// a joint that is neither rigid nor suppressed, set by no motion link or expression, which moves with
/// those taken before it held (its loops closing round them, as a drive closes them). A drag that
/// slides may move any of them, a touch held closing a loop through the two parts it holds, so these
/// are the values asked which move a pair ([`motions`]). `None` where the design's solve is not laid
/// out once ([`joints::Prepared`]).
pub(crate) fn free_values(s: &Session) -> Option<Vec<Coord>> {
    let ground = Ground::of(s);
    let asm = &ground.base.assembly;
    let linked: std::collections::BTreeSet<Coord> = asm.links.iter().map(|l| (l.b, l.ib)).collect();
    let mut prepared = joints::Prepared::new(&ground.base, &ground.state, &ground.held_contents)?;
    let start = prepared.solve(&[], &joints::Held::new())?;
    let (open, failed): (Vec<u64>, Vec<u64>) = (start.conflicts.iter().map(|c| c.0).collect(), start.errors.iter().map(|e| e.0).collect());
    let value = |&(id, i): &Coord| asm.joints.iter().find(|j| j.id == id).and_then(|j| j.values.get(i).copied()).unwrap_or(0.0);
    let mut out: Vec<Coord> = Vec::new();
    for j in asm.joints.iter().filter(|j| !j.suppressed && j.kind != joints::JointKind::Rigid) {
        for i in 0..j.kind.dofs().len() {
            if linked.contains(&(j.id, i)) || j.exprs.values.get(i).is_some_and(Option::is_some) {
                continue;
            }
            let mut held: joints::Held = out.iter().map(|c| (*c, value(c))).collect();
            held.insert((j.id, i), value(&(j.id, i)));
            let moves = [PROBE, -PROBE].into_iter().any(|by| {
                let mut q = j.values.clone();
                if q.len() <= i {
                    q.resize(i + 1, 0.0);
                }
                q[i] += by;
                prepared
                    .solve(&[(j.id, q)], &held)
                    .is_some_and(|sol| sol.conflicts.iter().all(|c| open.contains(&c.0)) && sol.errors.iter().all(|e| failed.contains(&e.0)))
            });
            if moves {
                out.push((j.id, i));
            }
        }
    }
    Some(out)
}

/// Which of `candidates` move the pair against each other where `s` stands, and how far (mm per
/// unit: rad or mm).
#[derive(Clone, Debug)]
pub(crate) struct Motions {
    pub(crate) moving: Vec<(Coord, f64)>,
    pub(crate) placements: usize,
}

/// Each of `candidates` moved a little alone (the others held where they are, loops closed as a drive
/// closes them): which move the pair against each other, and how far a point of it moves per unit.
/// Two that move it the same way are refused ([`Uncovered::Dependent`]): one curve can't be drawn in
/// them. So are parts that are not flat. A candidate whose move opens a loop either way does not move.
pub(crate) fn motions(s: &Session, pair: &Pair, candidates: &[Coord]) -> Result<Motions, Uncovered> {
    motions_in(s, pair, candidates, None)
}

/// [`motions`] with the design's contact geometry made already ([`Rig::new_in`]).
pub(super) fn motions_in(s: &Session, pair: &Pair, candidates: &[Coord], all: Option<&ContactGeometry>) -> Result<Motions, Uncovered> {
    let ground = Ground::of(s);
    let mut rig = Rig::new_in(&ground, s, pair, candidates, all)?;
    let from = rig.from.clone();
    rig.place(&from);
    let f0 = rig.frames().ok_or(Uncovered::NotAPair)?;
    for b in &rig.bodies {
        rig.geo.flat_gap(*b, &f0).ok_or(Uncovered::NotFlat)?;
    }
    let r0 = rig.relative(&f0).ok_or(Uncovered::NotAPair)?;
    let mut moving = Vec::new();
    let mut twists: Vec<Vec<f64>> = Vec::new();
    for (k, c) in candidates.iter().enumerate() {
        let mut x = from.clone();
        let mut by = PROBE;
        x[k] += by;
        if !rig.place(&x) {
            by = -PROBE;
            x[k] = from[k] + by;
            if !rig.place(&x) {
                continue;
            }
        }
        let f1 = rig.frames().ok_or(Uncovered::NotAPair)?;
        let travel = rig.travel(&f0, &f1).ok_or(Uncovered::NotAPair)?;
        if travel > MOVES {
            let r1 = rig.relative(&f1).ok_or(Uncovered::NotAPair)?;
            twists.push(r0.iter().flatten().zip(r1.iter().flatten()).map(|(p, q)| (q - p) / by).collect());
            moving.push((*c, travel / PROBE));
        }
    }
    if let [u, v] = twists.as_slice() {
        let (uu, vv, uv) = (dot_n(u, u), dot_n(v, v), dot_n(u, v));
        if uu * vv - uv * uv <= 1e-8 * uu * vv {
            return Err(Uncovered::Dependent);
        }
    }
    Ok(Motions { moving, placements: rig.placements })
}

/// A pair of bodies of the contact sets, and what moves it ([`watched_in`]).
#[derive(Clone, Debug)]
pub(crate) struct Watched {
    pub(crate) bodies: (usize, usize),
    /// The two set members it is under.
    pub(crate) names: (String, String),
    /// The values asked that move the two against each other; `None` where it can't be told (a pair
    /// of the two members' bodies is not flat, or the design can't be placed).
    pub(crate) moved_by: Option<Vec<Coord>>,
    /// Where its gap was measured last (every body's frame, as the design's contact geometry numbers
    /// them), and the gap there: a ride that bounds how far the two came since needs no measure.
    pub(crate) at: Option<(Vec<Mat>, f64)>,
}

/// Each pair of bodies of the contact sets (`all`, of `s`) but those of `pair`, with which of
/// `candidates` move it where `s` stands: each moved a little alone, as [`motions`] moves it, every
/// pair measured at the one placement (where two move a pair the same way, both are named).
pub(super) fn watched_in(s: &Session, candidates: &[Coord], all: &ContactGeometry, pair: &Pair) -> Vec<Watched> {
    let key = pair.key();
    let key = (MemberKey::Occurrence(key.0), MemberKey::Occurrence(key.1));
    let mut list: Vec<(Watched, (MemberKey, MemberKey))> = all
        .pair_list()
        .map(|(a, b, x, y)| (Watched { bodies: (a, b), names: (x.1.clone(), y.1.clone()), moved_by: None, at: None }, member_pair(&x.0, &y.0)))
        .filter(|(_, k)| *k != key)
        .collect();
    let ground = Ground::of(s);
    let placed = Rig::new_in(&ground, s, pair, candidates, Some(all)).ok().and_then(|mut rig| {
        let from = rig.from.clone();
        rig.place(&from);
        let f0 = all.frames(rig.session()).ok()?;
        Some((rig, from, f0))
    });
    let Some((mut rig, from, f0)) = placed else {
        return list.into_iter().map(|(w, _)| w).collect();
    };
    // A pair of set members is told where all its pairs of bodies are flat.
    let flat: Vec<bool> = list.iter().map(|(_, k)| list.iter().filter(|(_, x)| x == k).all(|(w, _)| all.flat_gap(w.bodies, &f0).is_some())).collect();
    let mut moved: Vec<Vec<Coord>> = vec![Vec::new(); list.len()];
    for (k, c) in candidates.iter().enumerate() {
        let mut x = from.clone();
        x[k] += PROBE;
        if !rig.place(&x) {
            x[k] = from[k] - PROBE;
            if !rig.place(&x) {
                continue;
            }
        }
        let Ok(f1) = all.frames(rig.session()) else { continue };
        let travel: Vec<f64> = list.iter().map(|(w, _)| all.relative_travel(w.bodies, &f0, &f1).unwrap_or(f64::INFINITY)).collect();
        // As far as any pair of bodies of the two members moves.
        for (i, (_, k)) in list.iter().enumerate() {
            let most = list.iter().zip(&travel).filter(|((_, x), _)| x == k).map(|(_, t)| *t).fold(0.0, f64::max);
            if most > MOVES {
                moved[i].push(*c);
            }
        }
    }
    for (i, (w, _)) in list.iter_mut().enumerate() {
        if flat[i] {
            w.moved_by = Some(std::mem::take(&mut moved[i]));
        }
    }
    list.into_iter().map(|(w, _)| w).collect()
}

fn dot_n(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A value of one joint at which a pair one value moves is at the target gap.
#[derive(Clone, Debug)]
pub(crate) struct StopValue {
    pub(crate) value: f64,
    /// The gap grows as the value does: the clear side is above it.
    pub(crate) rising: bool,
    pub(crate) gap: f64,
    pub(crate) piece: Option<PieceInfo>,
}

/// The values of the one joint value that moves a pair at which its gap is the target, over one turn
/// (an angle) or as far as the two can come near each other (a distance), the joint's limits left out.
#[derive(Clone, Debug)]
pub(crate) struct Stops {
    pub(crate) pair: Pair,
    pub(crate) coord: Coord,
    pub(crate) range: (f64, f64),
    /// The gap (mm).
    pub(crate) target: f64,
    pub(crate) values: Vec<StopValue>,
    pub(crate) placements: usize,
    /// The scan ran out of placements before it was done.
    pub(crate) incomplete: bool,
}

/// A sample of a scan: the value, the gap less the target (`None`: blocked), where the bodies are.
#[derive(Clone)]
struct Sample {
    v: f64,
    off: Option<f64>,
    frames: Vec<Mat>,
}

impl Stops {
    /// Scans `coord` (moving the pair `scale` mm per unit) for where the pair is at the target gap.
    /// Between two samples the gap changes by no more than a point of the pair moves (the travel of
    /// its boxes' corners), so a stretch whose gaps at the ends leave more than that is passed as it
    /// is; others are halved, down to a few touch bands of travel near a stop, and a quarter of the
    /// thinnest body where the two are blocked. A stop narrower than that can be missed.
    pub(crate) fn build(s: &Session, pair: &Pair, coord: Coord, scale: f64) -> Result<Stops, Uncovered> {
        let ground = Ground::of(s);
        let mut rig = Rig::new(&ground, s, pair, &[coord])?;
        let target = rig.target;
        let v0 = rig.from.first().copied().unwrap_or(0.0);
        let angle = s.doc.assembly.joints.iter().find(|j| j.id == coord.0).is_some_and(|j| j.kind.is_angle(coord.1));
        let g0 = match rig.gap_at(&[v0]) {
            Some(At::Clear(g)) => g,
            Some(At::Blocked) => 0.0,
            None => return Err(Uncovered::NotFlat),
        };
        let range = if angle {
            (v0 - PI, v0 + PI)
        } else {
            let size: f64 =
                rig.bodies.iter().map(|(a, b)| rig.geo.body_size(*a).unwrap_or(0.0) + rig.geo.body_size(*b).unwrap_or(0.0)).fold(0.0, f64::max);
            let r = 1.01 * (size + g0) / scale.max(1e-12);
            (v0 - r, v0 + r)
        };
        let near = (4.0 * target).max(1e-6);
        let blocked_step = rig.geo.sweep_step();
        let chunks = if angle { 72 } else { 8 };
        let sample = |rig: &mut Rig, v: f64| -> Option<Sample> {
            let off = match rig.gap_at(&[v])? {
                At::Clear(g) => Some(g - target),
                At::Blocked => None,
            };
            Some(Sample { v, off, frames: rig.frames()? })
        };
        let mut samples = Vec::with_capacity(chunks + 1);
        for k in 0..=chunks {
            let v = range.0 + (range.1 - range.0) * k as f64 / chunks as f64;
            samples.push(sample(&mut rig, v).ok_or(Uncovered::NotFlat)?);
        }
        let mut stack: Vec<(Sample, Sample)> = samples.windows(2).rev().filter_map(|w| Some((w.first()?.clone(), w.get(1)?.clone()))).collect();
        let mut values = Vec::new();
        let mut incomplete = false;
        let mut pieces = Vec::new();
        while let Some((a, b)) = stack.pop() {
            if rig.placements > SCAN_PLACEMENTS {
                incomplete = true;
                break;
            }
            let dv = (b.v - a.v).abs();
            // A turn moves a point along an arc, a little further than between its ends.
            let arc = if angle && dv > 0.0 { 0.5 * dv / (0.5 * dv).det_sin() } else { 1.0 };
            let travel = 1.01 * arc * rig.travel(&a.frames, &b.frames).unwrap_or(f64::INFINITY);
            let crossing = match (a.off, b.off) {
                (Some(fa), Some(fb)) if fa > 0.0 && fb > 0.0 => {
                    if fa + fb > travel || travel < near {
                        continue;
                    }
                    false
                }
                (Some(fa), Some(fb)) if fa < 0.0 && fb < 0.0 => {
                    if -fa - fb > travel || travel < near {
                        continue;
                    }
                    false
                }
                (Some(_), Some(_)) => true,
                (Some(f), None) | (None, Some(f)) if f > 0.0 => true,
                _ => {
                    if travel < blocked_step {
                        continue;
                    }
                    false
                }
            };
            if !crossing {
                let Some(m) = sample(&mut rig, 0.5 * (a.v + b.v)) else { continue };
                stack.push((m.clone(), b));
                stack.push((a, m));
                continue;
            }
            // From the end below the target (or blocked) to the one above.
            let (lo, hi) = if a.off.is_some_and(|f| f > 0.0) { (b, a) } else { (a, b) };
            let (Some(f_hi), toward) = (hi.off, (hi.v - lo.v).signum()) else { continue };
            let span = (hi.v - lo.v).abs();
            let mut eval = |x: f64| match rig.gap_at(&[lo.v + toward * x])? {
                At::Clear(g) => Some(Some(g - target)),
                At::Blocked => Some(None),
            };
            let Some(root) = find_root(&mut eval, 0.5 * span, f_hi / span, span, SETTLE_TOL, 200, Some(((0.0, lo.off), (span, f_hi)))) else {
                continue;
            };
            let v = lo.v + toward * root.at;
            let piece = rig.place(&[v]).then(|| rig.frames()).flatten().and_then(|f| rig.touch_here(&f)).and_then(|(k, t)| {
                let i = piece_of(&rig, &mut pieces, k, &t)?;
                pieces.get(i as usize).cloned()
            });
            values.push(StopValue { value: v, rising: toward > 0.0, gap: root.off + target, piece });
            // What is left either side of the bracket the root was found in.
            let from = lo.v;
            for (end, out) in [(root.below, lo), (root.above, hi)] {
                let Some(x) = end else { continue };
                let Some(m) = sample(&mut rig, from + toward * x) else { continue };
                if (m.v - out.v).abs() > 0.0 {
                    stack.push(if m.v < out.v { (m, out) } else { (out, m) });
                }
            }
        }
        values.sort_by(|x, y| x.value.total_cmp(&y.value));
        Ok(Stops { pair: pair.clone(), coord, range, target, values, placements: rig.placements, incomplete })
    }

    pub(crate) fn bytes(&self) -> usize {
        std::mem::size_of::<Stops>() + self.values.len() * std::mem::size_of::<StopValue>()
    }
}

/// What the session keeps for a pair.
#[derive(Clone, Debug)]
pub(crate) enum Kind {
    /// No value given moves the pair: its gap never changes.
    Never,
    Stops(Stops),
    Curve(Box<Curve>),
}

/// The pair's place where it was built, to tell whether the mechanism still places it there.
#[derive(Clone, Debug)]
pub(crate) struct Reference {
    pub(crate) at: Vec<f64>,
    pub(crate) pose: Mat,
}

#[derive(Clone, Debug)]
pub(crate) struct Entry {
    /// Which entry it is: not taken again by another of the store (a pair may have more than one).
    pub(crate) id: u64,
    pub(crate) pair: (u64, u64),
    pub(crate) coords: Vec<Coord>,
    pub(crate) fingerprint: u64,
    pub(crate) reference: Option<Reference>,
    pub(crate) kind: Kind,
    used: u64,
}

impl Entry {
    fn bytes(&self) -> usize {
        std::mem::size_of::<Entry>()
            + match &self.kind {
                Kind::Never => 0,
                Kind::Stops(s) => s.bytes(),
                Kind::Curve(c) => c.bytes(),
            }
    }
}

/// The curves and stops a session has built (never saved, never undone): what a drag can follow.
/// Kept by the design they were built for ([`fingerprint`]: all of it but joint values and limits),
/// so one built before an edit is not found after it, and the memory cap ([`MAX_BYTES`]) lets the
/// least used go.
#[derive(Default)]
pub(crate) struct ContactCurves {
    entries: Vec<Entry>,
    clock: u64,
    /// Stops a drag found no curve to follow at for a reason of the design alone (the design's
    /// fingerprint, the two parts the stop names either way round, and where the reason is the part it
    /// takes, the occurrence and path a reach takes): the next stop there slides as today without
    /// looking again.
    declined: VecDeque<(u64, (String, String), Option<(u64, Vec<u64>)>)>,
    /// What moves each pair of bodies of the contact sets, by the design's fingerprint and the values
    /// asked ([`watched_in`]).
    watched: VecDeque<(u64, Vec<Coord>, Vec<Watched>)>,
    /// Counts every change that can change what a stop joins: an entry made, dropped or handed out to
    /// be changed ([`ContactCurves::entry_mut`]), what moves the pairs of a design measured.
    changes: u64,
    /// The last join refused where the drive stopped off the curve its stop finds ([`Refused`]). One
    /// is all that can hold: working out another join hands an entry out, which counts as a change.
    refused: Option<Refused>,
}

/// A join refused for where a drive stopped: off the curve it finds there, nothing built. All it was
/// worked out from: the design ([`fingerprint`] and [`state_of`]), the two parts the stop names, and
/// the store ([`ContactCurves::changes`] once the join was done); and the entry it found.
struct Refused {
    fingerprint: u64,
    state: String,
    names: (String, String),
    entry: usize,
    changes: u64,
}

/// Most stops [`ContactCurves`] remembers declining, and most designs it remembers what moves their
/// pairs for.
const DECLINED: usize = 64;
const WATCHED: usize = 8;

/// The two names in one order.
fn sorted<'a>(names: (&'a str, &'a str)) -> (&'a str, &'a str) {
    if names.0 <= names.1 { names } else { (names.1, names.0) }
}

impl ContactCurves {
    /// Whether a stop on `names` was declined before in the design `fingerprint`: for the pair alone
    /// (`grab` `None`), or for a reach of `grab` (occurrence, path).
    pub(crate) fn declined(&self, fingerprint: u64, names: (&str, &str), grab: Option<(u64, &[u64])>) -> bool {
        let (x, y) = sorted(names);
        self.declined.iter().any(|(f, (a, b), g)| *f == fingerprint && a == x && b == y && g.as_ref().map(|(o, p)| (*o, p.as_slice())) == grab)
    }

    /// Remembers declining a stop (see [`ContactCurves::declined`]), the oldest let go past [`DECLINED`].
    pub(crate) fn decline(&mut self, fingerprint: u64, names: (&str, &str), grab: Option<(u64, &[u64])>) {
        if self.declined(fingerprint, names, grab) {
            return;
        }
        if self.declined.len() >= DECLINED {
            self.declined.pop_front();
        }
        let (x, y) = sorted(names);
        self.declined.push_back((fingerprint, (x.to_string(), y.to_string()), grab.map(|(o, p)| (o, p.to_vec()))));
    }

    /// What moves each pair of bodies of the contact sets of the design `fingerprint` ([`watched_in`]
    /// of `s` for `candidates`): found where it was measured before, else measured and kept.
    pub(super) fn watched(&mut self, s: &Session, fingerprint: u64, candidates: &[Coord], all: &ContactGeometry, pair: &Pair) -> Vec<Watched> {
        if let Some((_, _, w)) = self.watched.iter().find(|(f, c, _)| *f == fingerprint && c == candidates) {
            return w.clone();
        }
        let w = watched_in(s, candidates, all, pair);
        if self.watched.len() >= WATCHED {
            self.watched.pop_front();
        }
        self.watched.push_back((fingerprint, candidates.to_vec(), w.clone()));
        self.changes += 1;
        w
    }

    /// Whether a join of a stop on `names` (as the stop names them) in the design `fingerprint`,
    /// `state` ([`state_of`]) was refused before with the store as it is now ([`ContactCurves::refuse`]):
    /// the same join would be refused again, all it is worked out from being the same. Where it was,
    /// the entry it found is used as that join uses it, so the store is left as the join leaves it.
    pub(super) fn refused(&mut self, fingerprint: u64, state: &str, names: (&str, &str)) -> bool {
        let changes = self.changes;
        let same =
            |r: &&Refused| r.changes == changes && r.fingerprint == fingerprint && r.names.0 == names.0 && r.names.1 == names.1 && r.state == state;
        let Some(entry) = self.refused.as_ref().filter(same).map(|r| r.entry) else {
            return false;
        };
        // As the join finds the entry (`find_or_start_in`) and takes it.
        if self.touched(entry).is_err() || self.entry_mut(entry).is_none() {
            return false;
        }
        if let Some(r) = &mut self.refused {
            r.changes = self.changes;
        }
        true
    }

    /// Remembers that a join of a stop on `names` in the design `fingerprint`, `state` found `entry` and
    /// was refused for where the drive stopped, nothing built (see [`ContactCurves::refused`]), in
    /// place of the one remembered before.
    pub(super) fn refuse(&mut self, fingerprint: u64, state: String, names: (&str, &str), entry: usize) {
        let names = (names.0.to_string(), names.1.to_string());
        self.refused = Some(Refused { fingerprint, state, names, entry, changes: self.changes });
    }

    /// Keeps where a ride measured the pairs of [`ContactCurves::watched`] last (`at`, in its order).
    pub(super) fn keep_measures(&mut self, fingerprint: u64, candidates: &[Coord], at: impl Iterator<Item = Option<(Vec<Mat>, f64)>>) {
        if let Some((_, _, w)) = self.watched.iter_mut().find(|(f, c, _)| *f == fingerprint && c == candidates) {
            for (w, at) in w.iter_mut().zip(at) {
                if at.is_some() {
                    w.at = at;
                }
            }
        }
    }

    pub(crate) fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub(crate) fn entry_mut(&mut self, i: usize) -> Option<&mut Entry> {
        self.clock += 1;
        self.changes += 1;
        let clock = self.clock;
        let e = self.entries.get_mut(i)?;
        e.used = clock;
        Some(e)
    }

    pub(crate) fn bytes(&self) -> usize {
        self.entries.iter().map(Entry::bytes).sum()
    }

    /// Throws away what was built from a design other than the one `fingerprint` is of; how many.
    pub(crate) fn forget_stale(&mut self, fingerprint: u64) -> usize {
        let before = self.entries.len();
        self.entries.retain(|e| e.fingerprint == fingerprint);
        self.changes += 1;
        before - self.entries.len()
    }

    /// The entry for the two parts `stop` names, moved by `candidates` (the joint values a drag
    /// moves): found among those built, or built (for a curve, only its start: [`Curve::extend`]
    /// builds it). A curve is the one through the place at the target gap nearest where `s` stands.
    pub(crate) fn find_or_start(&mut self, s: &Session, stop: &ContactStop, candidates: &[Coord]) -> Result<usize, Uncovered> {
        self.find_or_start_in(s, stop, candidates, fingerprint(s), None, true)
    }

    /// [`ContactCurves::find_or_start`] for the design of `fingerprint` ([`fingerprint`] of `s`),
    /// with its contact geometry made already ([`Rig::new_in`]). What was built for other designs is
    /// kept (a copy of the design tried with a change does not throw away the design's own): the
    /// memory cap ([`MAX_BYTES`]) lets the least used go. Without `stops`, a pair one value moves is
    /// refused ([`Uncovered::OneValue`]) before its stops are scanned for.
    pub(super) fn find_or_start_in(
        &mut self,
        s: &Session,
        stop: &ContactStop,
        candidates: &[Coord],
        fingerprint: u64,
        all: Option<&ContactGeometry>,
        stops: bool,
    ) -> Result<usize, Uncovered> {
        let pair = Pair::named(s, &stop.a, &stop.b).ok_or(Uncovered::NotAPair)?;
        let found = motions_in(s, &pair, candidates, all)?;
        let coords: Vec<Coord> = found.moving.iter().map(|(c, _)| *c).collect();
        let key = pair.key();
        let same = |e: &Entry| e.fingerprint == fingerprint && e.pair == key && e.coords == coords;
        let kind = match found.moving.as_slice() {
            [] => match self.entries.iter().position(|e| same(e) && matches!(e.kind, Kind::Never)) {
                Some(i) => return self.touched(i),
                None => Kind::Never,
            },
            [(c, scale)] => match self.entries.iter().position(|e| same(e) && matches!(e.kind, Kind::Stops(_))) {
                Some(i) => return self.touched(i),
                None if !stops => return Err(Uncovered::OneValue),
                None => Kind::Stops(Stops::build(s, &pair, *c, *scale)?),
            },
            [(p, sp), (q, sq)] => {
                let value =
                    |&(id, i): &Coord| s.doc.assembly.joints.iter().find(|j| j.id == id).and_then(|j| j.values.get(i).copied()).unwrap_or(0.0);
                let curve = Curve::start_in(s, &pair, [*p, *q], [*sp, *sq], [value(p), value(q)], all)?;
                let seed = curve.nodes.front().map_or([f64::NAN; 2], |n| n.at);
                let on = self.entries.iter().position(|e| same(e) && matches!(&e.kind, Kind::Curve(c) if c.near(seed) <= ON_CURVE));
                match on {
                    Some(i) => return self.touched(i),
                    None => Kind::Curve(Box::new(curve)),
                }
            }
            more => return Err(Uncovered::MoreThanTwo(more.len())),
        };
        let reference = reference(s, &pair, &coords, None, all);
        self.clock += 1;
        self.changes += 1;
        self.entries.push(Entry { id: self.clock, pair: key, coords, fingerprint, reference, kind, used: self.clock });
        self.keep_within(MAX_BYTES);
        Ok(self.entries.len() - 1)
    }

    fn touched(&mut self, i: usize) -> Result<usize, Uncovered> {
        self.entry_mut(i).ok_or(Uncovered::NotAPair)?;
        Ok(i)
    }

    /// Throws away the entries used least recently until they take no more than `bytes` (the last
    /// one made stays).
    pub(crate) fn keep_within(&mut self, bytes: usize) {
        while self.bytes() > bytes && self.entries.len() > 1 {
            let newest = self.entries.iter().map(|e| e.used).max().unwrap_or(0);
            let Some(oldest) = self.entries.iter().enumerate().filter(|(_, e)| e.used != newest).min_by_key(|(_, e)| e.used).map(|(i, _)| i) else {
                break;
            };
            self.entries.remove(oldest);
            self.changes += 1;
        }
    }

    /// Whether the mechanism as `s` has it still places the pair of entry `i` where it did when the
    /// entry was built, at the values it was built at (one placement): a joint value that is not one
    /// of the entry's and moves the pair, which the fingerprint leaves out, shows here.
    pub(crate) fn verify(&self, s: &Session, i: usize) -> bool {
        self.verify_in(s, i, fingerprint(s), None)
    }

    /// [`ContactCurves::verify`] for the design of `fingerprint`, its contact geometry made already.
    pub(super) fn verify_in(&self, s: &Session, i: usize, fingerprint: u64, all: Option<&ContactGeometry>) -> bool {
        let Some(e) = self.entries.get(i) else { return false };
        if e.fingerprint != fingerprint {
            return false;
        }
        let Some(r) = &e.reference else { return true };
        let pair = match &e.kind {
            Kind::Curve(c) => c.pair.clone(),
            Kind::Stops(st) => st.pair.clone(),
            Kind::Never => return true,
        };
        reference(s, &pair, &e.coords, Some(&r.at), all)
            .is_some_and(|now| now.pose.iter().flatten().zip(r.pose.iter().flatten()).all(|(a, b)| (a - b).abs() <= 1e-9))
    }

    /// The entry [`Entry::id`] names, where it is still kept.
    pub(crate) fn by_id(&self, id: u64) -> Option<usize> {
        self.entries.iter().position(|e| e.id == id)
    }
}

/// Where the pair stands with `coords` at `at` (where `s` has them when `None`).
fn reference(s: &Session, pair: &Pair, coords: &[Coord], at: Option<&[f64]>, all: Option<&ContactGeometry>) -> Option<Reference> {
    let ground = Ground::of(s);
    let mut rig = Rig::new_in(&ground, s, pair, coords, all).ok()?;
    let at = at.map_or_else(|| rig.from.clone(), <[f64]>::to_vec);
    if !rig.place(&at) {
        return None;
    }
    let pose = rig.relative(&rig.frames()?)?;
    Some(Reference { at, pose })
}

/// What [`fingerprint`] leaves out of the design, as text: every joint whole (values and limits
/// with the rest) and every occurrence whole (where it stands too: a placement starts from there).
/// With the fingerprint, all a stop's join is worked out from.
pub(crate) fn state_of(s: &Session) -> String {
    format!("{:?}{:?}", s.doc.assembly.joints, s.doc.occurrences)
}

/// What a curve is built from, but for joint values and limits: every joint (all but its values,
/// limits, captured and base values, and the expressions of those), motion link, contact set, rigid
/// group and named origin; each occurrence's place in the tree (and where a grounded one stands); and
/// every body of the model (its geometry and where it sits in its component). Anything else that
/// changes throws a curve away; more than needed, never less.
pub(crate) fn fingerprint(s: &Session) -> u64 {
    let mut h = DefaultHasher::new();
    let asm = &s.doc.assembly;
    for j in &asm.joints {
        let mut j = j.clone();
        j.values.clear();
        j.limits.clear();
        j.captured = None;
        j.base_values = None;
        j.base_exprs.clear();
        j.exprs.values.clear();
        j.exprs.limits.clear();
        format!("{j:?}").hash(&mut h);
    }
    format!("{:?}{:?}{:?}{:?}{:?}", asm.links, asm.contact_sets, asm.rigid_groups, asm.origins, asm.poses).hash(&mut h);
    (asm.contact_enabled, asm.contact_all).hash(&mut h);
    for o in &s.doc.occurrences {
        (o.id, o.component, o.parent, o.grounded).hash(&mut h);
        if o.grounded {
            format!("{:?}", o.transform).hash(&mut h);
        }
    }
    let state = s.model.state();
    for b in &state.bodies {
        b.name.hash(&mut h);
        match b.geometry_key() {
            Some(k) => k.hash(&mut h),
            // Nothing to know it by: this model's own.
            None => (Arc::as_ptr(&state) as usize).hash(&mut h),
        }
        s.doc.model_body_component(b).hash(&mut h);
        format!("{:?}", s.doc.model_body_offset(b)).hash(&mut h);
    }
    h.finish()
}
