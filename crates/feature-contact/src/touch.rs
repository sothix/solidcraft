//! Where two flat parts come nearest: which piece of each outline does, so that a caller can hold
//! the two there, each piece in its own part's frame.
use cad_geom::det::DetMath;
use cad_values::{Plane, Region2, Seg2, Vec2, Vec3};
use solidcraft_math::ArcMap;
use solidcraft_math::prelude::*;

use crate::pair::{DEPTH, gap};
use crate::pair::{FlatPair, MetLayers, one_in_other, thickness};
use crate::segments::{MEET, box_gap, inside, nearest};
use crate::{Layer, READ};

/// How much further apart than the nearest a pair of features may be and still be named with it
/// (mm): a part on a part that is not convex may touch it in two places at once.
pub const SAME_GAP: f64 = 1e-6;
/// How far an outline may turn where two of its pieces meet and still run on smoothly there (rad).
const SMOOTH: f64 = 1e-6;
/// How much further apart than the nearest the same pieces met on another layer may be and still
/// lead in its place (mm): the same face of a part on two of its layers, apart by rounding alone.
const TIED: f64 = 1e-9;

/// Whether two shapes lie on the same line, circle or point, to [`TIED`].
fn same_carrier(x: &Shape, y: &Shape) -> bool {
    let on_line = |a: Vec2, b: Vec2, p: Vec2| (b - a).len() > TIED && ((b - a).perp().dot(p - a) / (b - a).len()).abs() <= TIED;
    match (*x, *y) {
        (Shape::Edge { a, b }, Shape::Edge { a: c, b: d }) => on_line(a, b, c) && on_line(a, b, d),
        (Shape::Arc { center: c, radius: r, convex: v, .. }, Shape::Arc { center: d, radius: q, convex: w, .. }) => {
            v == w && (c - d).len() <= TIED && (r - q).abs() <= TIED
        }
        (Shape::Corner { at: p, .. }, Shape::Corner { at: q, .. }) => (p - q).len() <= TIED,
        (Shape::Cap, Shape::Cap) => true,
        _ => false,
    }
}

/// What of an outline is nearest the other part, in the plane of the outline. The material is to the
/// left of a piece, going from its start to its end.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Shape {
    /// A straight piece, from `a` to `b`.
    Edge { a: Vec2, b: Vec2 },
    /// A round piece, as [`Seg2::Arc`] has it: from `start` (rad) round by `sweep`. `convex`: the
    /// material is inside the circle (a boss's wall, `sweep` > 0); otherwise outside it (a hole's).
    Arc { center: Vec2, radius: f64, start: f64, sweep: f64, convex: bool },
    /// Where two pieces meet, at an angle: `turn` is how far the way round the outline turns there
    /// (rad), to the left (> 0: a convex corner) or to the right (< 0: a concave one). Where two
    /// pieces run on smoothly, each of them is named instead.
    Corner { at: Vec2, turn: f64 },
    /// A cap: the two parts lie one over the other, along the outlines' normal.
    Cap,
}

/// A piece of one part's outline, in that part's body frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Feature {
    pub shape: Shape,
    /// The outline's plane, through the body's origin: the shape's points are in it, `lo` and `hi`
    /// along its normal ([`Plane::to_world`] plus the normal times a level).
    pub plane: Plane,
    /// The levels of the layer the piece is on.
    pub lo: f64,
    pub hi: f64,
}

/// Two features, one of each part, where the two come nearest.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Touch {
    /// The layers they are on, by index in their outlines' layers.
    pub layers: (usize, usize),
    /// How far apart they are, as [`FlatPair::gap`] measures it.
    pub gap: f64,
    pub a: Feature,
    pub b: Feature,
    /// Their nearest points, each in its own body's frame: `gap` apart where the two stand.
    pub at: (Vec3, Vec3),
    /// Which pieces of the two outlines they are, for [`FlatPair::gap_leaving_out`]: the same at
    /// every placement of the two parts.
    pub key: TouchKey,
}

/// Which pieces of two outlines a [`Touch`] is between.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TouchKey {
    along: (usize, usize),
    layers: (usize, usize),
    a: Piece,
    b: Piece,
}

/// Which piece of a layer a feature is: a segment (an arc with the arcs of its circle that run on
/// from it, by the first of them), or the corner where a segment starts.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Piece {
    Along(usize),
    Corner(usize),
    Cap,
}

impl Piece {
    /// The segments of `layer` the piece is made of, or ends.
    fn segs(self, layer: &Layer) -> Vec<usize> {
        match self {
            Piece::Along(i) => run(layer, i).0,
            Piece::Corner(k) => layer.around.get(k).map(|n| vec![n.0, k]).unwrap_or_default(),
            Piece::Cap => Vec::new(),
        }
    }
}

type Key = ((usize, usize), Piece, Piece);

impl FlatPair<'_> {
    /// Where the two parts come nearest, for a placement where they are clear of each other: every
    /// pair of features, one of each outline, no more than [`SAME_GAP`] further apart than the
    /// nearest, nearest first (equal gaps in the order of the layers and of their outlines' pieces,
    /// and the nearest pieces on several layers first on the first of them, [`TIED`]).
    /// The layers looked at, and the least gap, are [`FlatPair::gap`]'s for `met`, to the last bit.
    /// Empty when there is nothing to measure, or the outlines do not give the gap.
    pub fn touches(&self, met: &MetLayers) -> Vec<Touch> {
        self.touches_within(met, SAME_GAP)
    }

    /// [`FlatPair::touches`] with every pair of features no more than `more` (mm, at least
    /// [`SAME_GAP`]) further apart than the nearest: the places where a part lying on another
    /// touches it at once, one of them held a little further off than the other.
    pub fn touches_within(&self, met: &MetLayers, more: f64) -> Vec<Touch> {
        let Some(least) = self.gap(met).filter(|g| g.is_finite()) else {
            return Vec::new();
        };
        let within = least + more.max(SAME_GAP);
        let all = met.is_empty() || met.along != self.along;
        let mut found: Vec<(Key, Touch)> = Vec::new();
        let mut keep = |key: Key, touch: Touch| match found.iter_mut().find(|(k, _)| *k == key) {
            Some((_, kept)) if kept.gap <= touch.gap => {}
            Some((_, kept)) => *kept = touch,
            None => found.push((key, touch)),
        };
        for (layers, a, b) in self.pairs().filter(|(layers, ..)| all || met.layers.contains(layers)) {
            // How far apart the two are across the outlines' plane (0 where their thicknesses overlap).
            let down = thickness(a, b).min(0.0);
            if !(down.abs() <= within) {
                continue;
            }
            // One over the other: [`FlatPair::gap`] measures between the caps alone. (Layers level
            // with each other that are clear and still have a point of one in the other only touch
            // along their outlines: a part lying flat against the side of another.)
            if over_each_other(a, b) {
                if let Some(p) = within_other(a, b) {
                    let gap = Vec2::new(0.0, down).len();
                    let touch = self.touch(layers, gap, (Shape::Cap, Shape::Cap), (p, p));
                    let key = TouchKey { along: self.along, layers, a: Piece::Cap, b: Piece::Cap };
                    keep((layers, Piece::Cap, Piece::Cap), Touch { key, ..touch });
                }
                continue;
            }
            for (i, (s, x)) in a.segs.iter().enumerate() {
                for (j, (t, y)) in b.segs.iter().enumerate() {
                    if Vec2::new(box_gap(x, y), down).len() > within {
                        continue;
                    }
                    for (d, p, q) in nearest(s, t) {
                        let gap = Vec2::new(d, down).len();
                        if gap > within {
                            continue;
                        }
                        let (mut fa, mut fb) = (features(a, i, p), features(b, j, q));
                        // Two straight pieces lying along each other (faces flat against each
                        // other): where an end of one is at an end of the other, the corner of each
                        // is on the straight piece of the other too, which a slide can hold.
                        if parallel_lines(s, t) {
                            for (f, layer, k) in [(&mut fa, a, i), (&mut fb, b, j)] {
                                if !f.iter().any(|(piece, _)| matches!(piece, Piece::Along(_))) {
                                    f.push(along(layer, k));
                                }
                            }
                        }
                        for &(pa, sa) in &fa {
                            for &(pb, sb) in &fb {
                                let touch = self.touch(layers, gap, (sa, sb), (p, q));
                                let key = TouchKey { along: self.along, layers, a: pa, b: pb };
                                keep((layers, pa, pb), Touch { key, ..touch });
                            }
                        }
                    }
                }
            }
        }
        let mut touches: Vec<(usize, Touch)> = found.into_iter().map(|(_, t)| t).enumerate().collect();
        touches.sort_by(|(_, x), (_, y)| x.gap.total_cmp(&y.gap));
        // Of the nearest pieces met again on other layers, the first found, so that the same one
        // leads from one placement to the next, at the least gap.
        if let Some((_, nearest)) = touches.first().copied() {
            let twin = touches
                .iter()
                .enumerate()
                .take_while(|(_, (_, t))| t.gap <= least + TIED)
                .filter(|(_, (_, t))| same_carrier(&t.a.shape, &nearest.a.shape) && same_carrier(&t.b.shape, &nearest.b.shape))
                .min_by_key(|(_, (i, _))| *i)
                .map(|(k, _)| k);
            if let Some(k) = twin.filter(|&k| k > 0) {
                let (_, mut first) = touches.remove(k);
                first.gap = least;
                touches.insert(0, (usize::MAX, first));
            }
        }
        touches.into_iter().map(|(_, t)| t).collect()
    }

    /// How far apart the line, circle or point that each piece of `key` lies on are (mm), for pieces
    /// of two layers level with each other (their thicknesses overlap). Where the two pieces are the
    /// nearest ([`FlatPair::touches`]) it is their gap; it runs on smoothly where another pair of
    /// pieces comes nearer, and past the pieces' ends, so that its rate of change at a place where the
    /// nearest pieces change is that of one pair alone. `None` for a key of other outlines, of caps,
    /// of layers one above the other, of two straight pieces, or of a straight piece and a hole's wall.
    pub fn carrier_gap(&self, key: &TouchKey) -> Option<f64> {
        if key.along != self.along {
            return None;
        }
        let (i, j) = key.layers;
        let (a, b) = (self.a.get(i)?, self.b.get(j)?);
        if thickness(a, b) < 0.0 {
            return None;
        }
        between(carrier(a, key.a)?, carrier(b, key.b)?)
    }

    /// [`FlatPair::gap`] with the touches `held` left out: for the layers of one, how near any
    /// other place of their outlines comes. The places of the outlines within `around` (mm) of where
    /// a held touch's pieces are nearest, on both parts at once, are left out; the rest of those
    /// pieces is not (a corner held on an edge still meets it with its other end). For the other
    /// layers it is [`FlatPair::gap`]'s.
    pub fn gap_leaving_out(&self, met: &MetLayers, held: &[TouchKey], around: f64) -> f64 {
        let all = met.is_empty() || met.along != self.along;
        self.pairs()
            .filter(|(layers, ..)| all || met.layers.contains(layers))
            .map(|(layers, a, b)| self.layer_gap(layers, a, b, held, around))
            .fold(f64::INFINITY, f64::min)
    }

    /// [`FlatPair::apart_until`] with the touches `held` left out of the gaps at both ends, as
    /// [`FlatPair::gap_leaving_out`] leaves them out.
    pub fn apart_until_leaving_out(&self, there: &FlatPair<'_>, met: &MetLayers, travel: f64, held: &[TouchKey], around: f64) -> bool {
        let over = |top: &Layer, bottom: &Layer| top.lo >= bottom.hi - DEPTH;
        self.along == there.along
            && self.pairs().zip(there.pairs()).all(|((layers, a, b), (_, c, d))| {
                (met.along == self.along && met.layers.contains(&layers))
                    || (over(a, b) && over(c, d))
                    || (over(b, a) && over(d, c))
                    || self.layer_gap(layers, a, b, held, around) + there.layer_gap(layers, c, d, held, around) > travel
            })
    }

    /// The gap between two layers of the pair with `held` left out ([`FlatPair::gap_leaving_out`]).
    fn layer_gap(&self, layers: (usize, usize), a: &Layer, b: &Layer, held: &[TouchKey], around: f64) -> f64 {
        let here: Vec<&TouchKey> = held.iter().filter(|k| k.along == self.along && k.layers == layers && k.a != Piece::Cap).collect();
        if here.is_empty() || over_each_other(a, b) {
            return gap(a, b);
        }
        // Where each held touch is now: the nearest points of its pieces.
        let mut at: Vec<(Vec2, Vec2)> = Vec::new();
        for key in here {
            let (on_a, on_b) = (key.a.segs(a), key.b.segs(b));
            let mut best: Option<(f64, Vec2, Vec2)> = None;
            for (s, _) in on_a.iter().filter_map(|i| a.segs.get(*i)) {
                for (t, _) in on_b.iter().filter_map(|j| b.segs.get(*j)) {
                    for c in nearest(s, t) {
                        if best.is_none_or(|b| c.0 < b.0) {
                            best = Some(c);
                        }
                    }
                }
            }
            at.extend(best.map(|(_, p, q)| (p, q)));
        }
        let left_out = |p: Vec2, q: Vec2| at.iter().any(|(x, y)| p.dist(*x) <= around && q.dist(*y) <= around);
        // Where an arc runs on into another of its circle, the end of each is no nearest point of the
        // round unless the other part is straight out from it there.
        let (seams_a, seams_b) = (seams(a), seams(b));
        let at_seam = |seams: &[(Vec2, Vec2)], p: Vec2, q: Vec2| {
            seams
                .iter()
                .any(|(at, c)| p.dist(*at) <= MEET && (p - *c).normalized().is_some_and(|r| r.cross(q - p).abs() > MEET.max(1e-9 * q.dist(p))))
        };
        let mut across = f64::INFINITY;
        for (s, x) in &a.segs {
            for (t, y) in &b.segs {
                if box_gap(x, y) < across {
                    for (d, p, q) in nearest(s, t) {
                        if d < across && !left_out(p, q) && !at_seam(&seams_a, p, q) && !at_seam(&seams_b, q, p) {
                            across = d;
                        }
                    }
                }
            }
        }
        Vec2::new(across, thickness(a, b).min(0.0)).len()
    }

    /// The touch of the layers `(i, j)` `gap` apart at the points `p` and `q` of the shapes, all in
    /// `a`'s outline's plane, given in the two bodies' frames.
    fn touch(&self, (i, j): (usize, usize), gap: f64, (sa, sb): (Shape, Shape), (p, q): (Vec2, Vec2)) -> Touch {
        let (pa, pb) = self.planes;
        let n = pa.normal();
        let (lo_a, hi_a) = self.a.get(i).map_or((0.0, 0.0), |l| (l.lo, l.hi));
        let (lo_b, hi_b) = self.b.get(j).map_or((0.0, 0.0), |l| (l.lo, l.hi));
        // The levels of the nearest points: one across from the other where the layers' thicknesses
        // overlap, else on the caps that face each other.
        let (la, lb) = if hi_a.min(hi_b) - lo_a.max(lo_b) >= 0.0 {
            let middle = 0.5 * (lo_a.max(lo_b) + hi_a.min(hi_b));
            (middle, middle)
        } else if lo_b >= hi_a {
            (hi_a, lo_b)
        } else {
            (lo_a, hi_b)
        };
        let (own_lo, own_hi) = self.b_levels.get(j).copied().unwrap_or((lo_b, hi_b));
        Touch {
            layers: (i, j),
            key: TouchKey { along: self.along, layers: (i, j), a: Piece::Cap, b: Piece::Cap },
            gap,
            a: Feature { shape: sa, plane: pa, lo: lo_a, hi: hi_a },
            b: Feature { shape: self.in_b(sb), plane: pb, lo: own_lo, hi: own_hi },
            at: (pa.to_world(p) + n * la, self.a_to_b.point(pa.to_world(q) + n * lb)),
        }
    }

    /// A shape of `b` as `a`'s plane has it, in `b`'s own: the material kept on its left.
    fn in_b(&self, shape: Shape) -> Shape {
        let (pa, pb) = self.planes;
        let back = |p: Vec2| pb.to_local(self.a_to_b.point(pa.to_world(p)));
        let arcs = ArcMap::rigid(back);
        match shape {
            Shape::Edge { a, b } if arcs.mirrored => Shape::Edge { a: back(b), b: back(a) },
            Shape::Edge { a, b } => Shape::Edge { a: back(a), b: back(b) },
            Shape::Arc { center, radius, start, sweep, .. } => {
                let arc = Seg2::Arc { center, radius, start, sweep }.mapped(back, arcs);
                shape_of(&if arcs.mirrored { arc.reversed() } else { arc })
            }
            Shape::Corner { at, turn } => Shape::Corner { at: back(at), turn },
            Shape::Cap => Shape::Cap,
        }
    }
}

/// Whether one of two layers lies over the other ([`one_in_other`]), and not beside it: layers level
/// with each other with a point of one in the other, where they are clear, only touch along their
/// outlines (the point is on the boundary of the other).
fn over_each_other(a: &Layer, b: &Layer) -> bool {
    thickness(a, b) <= DEPTH && one_in_other(a, b)
}

/// Whether two segments are straight and lie along each other, side by side: parallel, with spans
/// that overlap along them by more than [`SAME_GAP`]. (Two pieces on one line that meet end to end
/// touch only at their ends, not along a side.)
fn parallel_lines(s: &Seg2, t: &Seg2) -> bool {
    match (s, t) {
        (Seg2::Line { .. }, Seg2::Line { .. }) => match ((s.end() - s.start()).normalized(), (t.end() - t.start()).normalized()) {
            (Some(u), Some(w)) if u.cross(w).abs() <= SMOOTH => {
                let along = |p: Vec2| (p - s.start()).dot(u);
                let (lo, hi) = (along(t.start()).min(along(t.end())), along(t.start()).max(along(t.end())));
                hi.min(along(s.end())) - lo.max(0.0) > SAME_GAP
            }
            _ => false,
        },
        _ => false,
    }
}

/// A point of both parts, for layers one of which lies over the other: the start of a loop of one
/// that is in the other's material ([`one_in_other`]).
fn within_other(a: &Layer, b: &Layer) -> Option<Vec2> {
    let start = |of: &Layer, into: &Layer| {
        of.regions.iter().flat_map(Region2::loops).filter_map(|l| l.segs.first()).map(Seg2::start).find(|p| inside(*p, &into.segs))
    };
    start(a, b).or_else(|| start(b, a))
}

/// The shape of a segment.
fn shape_of(s: &Seg2) -> Shape {
    match *s {
        Seg2::Arc { center, radius, start, sweep } => Shape::Arc { center, radius, start, sweep, convex: sweep > 0.0 },
        // (Only lines and arcs are kept in an outline.)
        _ => Shape::Edge { a: s.start(), b: s.end() },
    }
}

/// The segments of `layer` that run on smoothly from its segment `i` round one circle, in order
/// along the loop (only `i` for a line), and the arc they make together.
fn run(layer: &Layer, i: usize) -> (Vec<usize>, Shape) {
    let Some((s, _)) = layer.segs.get(i) else { return (Vec::new(), Shape::Cap) };
    let Seg2::Arc { center, radius, .. } = *s else { return (vec![i], shape_of(s)) };
    // The next arc along of the same circle, joined smoothly.
    let same = |from: usize, to: usize| match (layer.segs.get(from), layer.segs.get(to)) {
        (Some((x @ Seg2::Arc { center: c0, radius: r0, .. }, _)), Some((y @ Seg2::Arc { center: c, radius: r, .. }, _))) => {
            let (u, w) = (x.end_tangent(), y.start_tangent());
            let on = |c: &Vec2, r: f64| c.dist(center) <= READ && (r - radius).abs() <= READ;
            on(c0, *r0) && on(c, *r) && u.cross(w).det_atan2(u.dot(w)).abs() <= SMOOTH
        }
        _ => false,
    };
    let mut first = i;
    for _ in 0..layer.segs.len() {
        match layer.around.get(first).map(|n| n.0) {
            Some(before) if before != i && same(before, first) => first = before,
            _ => break,
        }
    }
    let mut segs = vec![first];
    let mut last = first;
    for _ in 0..layer.segs.len() {
        match layer.around.get(last).map(|n| n.1) {
            Some(after) if after != first && same(last, after) => {
                segs.push(after);
                last = after;
            }
            _ => break,
        }
    }
    let sweep: f64 = segs.iter().filter_map(|k| layer.segs.get(*k)).map(|(s, _)| if let Seg2::Arc { sweep, .. } = *s { sweep } else { 0.0 }).sum();
    let start = match layer.segs.get(first) {
        Some((Seg2::Arc { start, .. }, _)) => *start,
        _ => 0.0,
    };
    (segs, Shape::Arc { center, radius, start, sweep, convex: sweep > 0.0 })
}

/// Where arcs of `layer` run on into another arc of their circle: the point, and the centre.
fn seams(layer: &Layer) -> Vec<(Vec2, Vec2)> {
    (0..layer.segs.len())
        .filter_map(|i| {
            let next = layer.around.get(i)?.1;
            let (segs, _) = run(layer, i);
            let (arc @ Seg2::Arc { center, .. }, _) = layer.segs.get(i)? else { return None };
            (next != i && segs.contains(&next)).then(|| (arc.end(), *center))
        })
        .collect()
}

/// What a piece of an outline lies on, in the plane its layer is given in.
#[derive(Clone, Copy)]
enum Carrier {
    /// A straight piece's line: through `a`, along the unit `d`.
    Line { a: Vec2, d: Vec2 },
    /// A round piece's circle; `convex` as [`Shape::Arc`] has it.
    Circle { center: Vec2, radius: f64, convex: bool },
    /// A corner.
    Point(Vec2),
}

fn carrier(layer: &Layer, piece: Piece) -> Option<Carrier> {
    match piece {
        Piece::Along(i) => match run(layer, i).1 {
            Shape::Edge { a, b } => Some(Carrier::Line { a, d: (b - a).normalized()? }),
            Shape::Arc { center, radius, convex, .. } => Some(Carrier::Circle { center, radius, convex }),
            _ => None,
        },
        Piece::Corner(k) => Some(Carrier::Point(layer.segs.get(k)?.0.start())),
        Piece::Cap => None,
    }
}

/// The distance between two carriers, as two pieces on them touching from outside each other have
/// it (a round in a hole: from inside the hole's wall).
fn between(x: Carrier, y: Carrier) -> Option<f64> {
    use Carrier::{Circle, Line, Point};
    let from_line = |p: Vec2, a: Vec2, d: Vec2| d.cross(p - a).abs();
    let from_circle = |p: Vec2, center: Vec2, radius: f64, convex: bool| if convex { p.dist(center) - radius } else { radius - p.dist(center) };
    match (x, y) {
        (Point(p), Point(q)) => Some(p.dist(q)),
        (Point(p), Line { a, d }) | (Line { a, d }, Point(p)) => Some(from_line(p, a, d)),
        (Point(p), Circle { center, radius, convex }) | (Circle { center, radius, convex }, Point(p)) => Some(from_circle(p, center, radius, convex)),
        (Line { a, d }, Circle { center, radius, convex: true }) | (Circle { center, radius, convex: true }, Line { a, d }) => {
            Some(from_line(center, a, d) - radius)
        }
        (Circle { center: c0, radius: r0, convex: true }, Circle { center: c1, radius: r1, convex: true }) => Some(c0.dist(c1) - r0 - r1),
        (Circle { center: c0, radius: r0, convex: true }, Circle { center: c1, radius: r1, convex: false })
        | (Circle { center: c1, radius: r1, convex: false }, Circle { center: c0, radius: r0, convex: true }) => Some(r1 - c0.dist(c1) - r0),
        _ => None,
    }
}

/// Segment `i` of `layer` as a piece: an arc with the arcs of its circle that run on from it.
fn along(layer: &Layer, i: usize) -> (Piece, Shape) {
    let (segs, shape) = run(layer, i);
    (Piece::Along(segs.iter().copied().min().unwrap_or(i)), shape)
}

/// What of `layer` its segment `i` has at its point `p`: the segment, or, at one of its ends, the
/// corner there, or both segments that run on smoothly from there (one, for two arcs of a circle).
fn features(layer: &Layer, i: usize, p: Vec2) -> Vec<(Piece, Shape)> {
    let Some((s, _)) = layer.segs.get(i) else { return Vec::new() };
    let after = layer.around.get(i).map(|n| n.1);
    let corner = if p.dist(s.start()) <= MEET {
        Some(i)
    } else if p.dist(s.end()) <= MEET {
        after
    } else {
        None
    };
    let at = |k: usize| Some((layer.around.get(k)?.0, &layer.segs.get(layer.around.get(k)?.0)?.0, &layer.segs.get(k)?.0));
    let Some((k, (before, into, from))) = corner.and_then(|k| Some((k, at(k)?))) else {
        return vec![along(layer, i)];
    };
    let (u, w) = (into.end_tangent(), from.start_tangent());
    let turn = u.cross(w).det_atan2(u.dot(w));
    if turn.abs() > SMOOTH {
        return vec![(Piece::Corner(k), Shape::Corner { at: from.start(), turn })];
    }
    let (x, y) = (along(layer, before), along(layer, k));
    if x.0 == y.0 { vec![x] } else { vec![x, y] }
}
