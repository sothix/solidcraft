//! Where two flat parts come nearest: which piece of each outline does, so that a caller can hold
//! the two there, each piece in its own part's frame.
use cad_geom::det::DetMath;
use cad_values::{Plane, Region2, Seg2, Vec2, Vec3};
use solidcraft_math::ArcMap;
use solidcraft_math::prelude::*;

use crate::Layer;
use crate::pair::{FlatPair, MetLayers, one_in_other, thickness};
use crate::segments::{MEET, box_gap, inside, nearest};

/// How much further apart than the nearest a pair of features may be and still be named with it
/// (mm): a part on a part that is not convex may touch it in two places at once.
pub const SAME_GAP: f64 = 1e-6;
/// How far an outline may turn where two of its pieces meet and still run on smoothly there (rad).
const SMOOTH: f64 = 1e-6;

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
}

/// Which piece of a layer a feature is: one of its segments, or the corner where a segment starts.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Piece {
    Along(usize),
    Corner(usize),
    Cap,
}

type Key = ((usize, usize), Piece, Piece);

impl FlatPair<'_> {
    /// Where the two parts come nearest, for a placement where they are clear of each other: every
    /// pair of features, one of each outline, no more than [`SAME_GAP`] further apart than the
    /// nearest, nearest first (equal gaps in the order of the layers and of their outlines' pieces).
    /// The layers looked at, and the least gap, are [`FlatPair::gap`]'s for `met`, to the last bit.
    /// Empty when there is nothing to measure.
    pub fn touches(&self, met: &MetLayers) -> Vec<Touch> {
        let least = self.gap(met);
        if !least.is_finite() {
            return Vec::new();
        }
        let within = least + SAME_GAP;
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
            // One over the other: [`FlatPair::gap`] measures between the caps alone.
            if one_in_other(a, b) {
                if let Some(p) = within_other(a, b) {
                    let gap = Vec2::new(0.0, down).len();
                    keep((layers, Piece::Cap, Piece::Cap), self.touch(layers, gap, (Shape::Cap, Shape::Cap), (p, p)));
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
                        for (pa, sa) in features(a, i, p) {
                            for (pb, sb) in features(b, j, q) {
                                keep((layers, pa, pb), self.touch(layers, gap, (sa, sb), (p, q)));
                            }
                        }
                    }
                }
            }
        }
        let mut touches: Vec<Touch> = found.into_iter().map(|(_, t)| t).collect();
        touches.sort_by(|x, y| x.gap.total_cmp(&y.gap));
        touches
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

/// What of `layer` its segment `i` has at its point `p`: the segment, or, at one of its ends, the
/// corner there, or both segments that run on smoothly from there.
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
        return vec![(Piece::Along(i), shape_of(s))];
    };
    let (u, w) = (into.end_tangent(), from.start_tangent());
    let turn = u.cross(w).det_atan2(u.dot(w));
    if turn.abs() > SMOOTH {
        return vec![(Piece::Corner(k), Shape::Corner { at: from.start(), turn })];
    }
    let mut out = vec![(Piece::Along(before), shape_of(into))];
    if before != k {
        out.push((Piece::Along(k), shape_of(from)));
    }
    out
}
