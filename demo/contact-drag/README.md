# Contact drag demo: a linkage that slides along its contacts

This folder belongs to the demo branch for the sliding proposal on the collision and contact RFC
(issue 10040, item 2). The branch is demo code to try the behaviour. It is not meant to be merged
as it stands.

## Files

| File | What it is |
|---|---|
| `linkage.sc` | A real hand-tool linkage: 37 bodies, pin joints, one closed loop, contact sets on its nine near pairs. All parts are flat plates and pins. |
| `long_drag.json` | 720 `joint.reach` steps of 0.5 mm that drag one hook plate out and back. This is the benchmark drag. |
| `jaw_open.json` | Puts the linkage in its latched position with contact sets off, then pulls the hook plate open in 21 steps with contact sets on. This is the case sliding is for. |

## Running

Use a command-line build of this branch:

```
solidcraft-cli run demo/contact-drag/jaw_open.json --in <copy of linkage.sc> --results --json-out out.json
```

Work on a copy: the script moves the design. The switches are environment variables:

| Variable | Effect |
|---|---|
| `SOLIDCRAFT_CONTACT_SLIDE=1` | A reach that a contact stops holds that touch and goes on along it (the `slide` field on `joint.reach` does the same per command). |
| `SOLIDCRAFT_CONTACT_SLIDE=0` | Sliding off. Behaves as `main`. |
| `SOLIDCRAFT_CONTACT_CURVES=0` | With sliding on, slide without stored contact curves. |

## What it shows

`jaw_open.json`, last step:

| | Jaws (`Centre pin`) | Stopped by |
|---|---|---|
| Sliding off | 0.1696 degrees | the latch sleeve against the handle, at the first touch |
| Sliding on | 1.3527 degrees (the jaws' normal end stop) | top link on hook plate; the handle's catch rode round the sleeve and lifted the handle by itself |

`long_drag.json`, whole drag on one Linux machine (i9-10900, `profiling` profile built with
`CARGO_INCREMENTAL=0`, median of 6 runs, interleaved):

| Mode | Wall time |
|---|---|
| Sliding off | 1.79 s |
| Sliding on, stored curves | 3.05 s |
| Sliding on, no stored curves | 4.76 s |

With sliding on, an exact clearance check after every step of every drag finds no overlap. The
smallest gap is 0.00087 mm on the long drag. A made-up suite of nine small linkages
(round tips on edges, pins in slots, flat bars on faces, four-bars, pushed gates) gives the same
result: 8,292 exact checks and no overlap.

## Known limits of this demo code

- Sliding covers flat parts only (the parts the outline check reads). Other pairs stop as on `main`.
- A tip sliding round an outside corner stops at the end of the face, then jumps the corner on the
  next step.
- At the far rim of a wide hole in an edge, a tip can stall for 4 to 12 steps.
- A reach that slides writes each solved placement back exactly. `main` skips a placement that moves
  less than 2.5e-5 mm, and the slide's root searches need the small moves. Sliding off is unchanged.
