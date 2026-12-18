# How the photo happened: what the evidence supports

These are results of one-off experiments on the photo and on the detailed
measurements of it, except for the first section, which describes the formulas
that draw the picture.

Errors are RMS distances in pixels between predicted and measured lines, unless
stated otherwise.

## The movement is simple — supported

The tip of the lamp moves at nearly constant velocity between a few changes:

| Flashes | Velocity in px per flash (right, down) |
|---|---|
| 0 to about 15 | (25, 44) |
| 15 to 33 | (22, 38) |
| 33 to 45 | (37, −12) |
| 45 to 62 | (76, −26) |

The turn at flash 32.7 is over within about one flash; the other changes take
several. With two changes instead of three, the tips are 8 px off; with three, 1.1 px.
A sudden turn like this would fit a bump, but the photo does not show its cause.

With the lamp's direction as a polynomial of 100 terms in time and distance, the
curves lie 0.86 px (RMS) from the photo's clearly visible lines.

## Ghost lines: a faint echo of the lamp — supported

Many strands have a faint copy beside them that travels with them from flash to
flash.

| | Typical offset (right, down) | Spread across flashes |
|---|---|---|
| Echo, flashes 2–33 | (−14, +9) px | 5, 4 px |
| Control: same search midway between strands | (−4, +4) px | 16, 20 px |

- Flashes 16–24 are the most consistent, at about (−16, +6) px.
- The pale outline 16–20 px outside the left edge fits the same shift.
- Some faint strands near the bottom corner appear twice, side by side.
- The shift is not constant over the whole photo. On the far right it is about
  (−6, +4) px, and at the bottom corner no single shift fits.
- A double reflection in glass or in the lens would look like this. The photo does
  not show which.

The formulas leave these echoes out.

## The line is not the same everywhere

Measured across 18,879 points, the line's width varies smoothly, from about 4.0 to
5.4 px in the green channel. It is thinnest in the bright middle of the frame. One
fixed line shape misses by 13.1 levels; a smoothly varying one by about 9.5 on
points left out of the fit. The cause was not tested.

## Two fronts where strands stop — real, cause unknown

Flashes 27–41 are only partly recorded. Their cut-off points lie on two smooth
curves about three to four flashes apart, and the dark seam in the glow runs
between them.

Two fronts that are quadratic in x and y (12 numbers) reproduce nearly all line ends.
A gap that lasts equally long everywhere does not fit: it is longer on the left.

A gap between two merged exposures would produce this. However, one front advances
mainly sideways and the other mainly downwards. A simple rolling shutter would
move both the same way, so that explanation is incomplete.

## Glow: smeared lamp light — plausible, not proven

The test: can the glow be one fixed patch of light, never negative, carried along
by the strand motion and summed over all flashes?

| Motion used | Unexplained in held-out areas |
|---|---|
| True motion, gap read from the strand ends | 28% |
| True motion, no gap | 49% |
| Nine altered versions, including the one above | 34–67% |

That favours the idea. A second test weakens it. When a genetic search was free to
choose the gap, a path turned by 90° scored better (25%) than the true path (46%).
The patch is flexible enough to imitate the glow with the wrong motion, so a good
score is not proof. (The two tests used different held-out areas.)

The formulas now use a stricter version: 24 soft spots that ride on the lamp, an even
haze, and no negative light. The result is 8.2 levels (of 255, RMS) from the photo's
glow. Some of these spots may only imitate light that had another source.

The same gap has to cut both lines and glow. This costs accuracy: with a gap of its
own, the glow fits better, but that gap does not match where the lines end. The dark
seam is therefore fainter than in the photo.

## 3D: a moving camera and a flat lamp — partly supported

One well-recorded strand (flash 42) served as the lamp's shape. Every other flash
then had to be the same flat shape seen from another position.

| What changes between flashes | Numbers per flash | Error |
|---|---|---|
| Sliding only | 2 | 44.7 px |
| Camera turns only | 3 | 18.4 px or more |
| Sliding, turning, zooming | 4 | 13.3 px |
| Camera turns and moves (genetic search) | 6 | 3.6 px |

- Turning alone does not fit. The phone and lamp also changed relative position.
  The photo cannot tell which of the two moved.
- 3.6 px is close but not exact; the median is 1.4 px. Flashes 11–27 are off by
  4–7 px. The lamp may not be perfectly flat, or flash 42 may be an imperfect
  template.
- **The lens and true distances are undetermined.** Four searches returned focal
  lengths of 1,362, 1,409, 1,666 and 2,820 px with similar scores. Different
  combinations of lens, lamp tilt and distance give nearly the same picture.

## Most consistent account

A thin, bright, J-shaped light flickered while the phone and the light moved
relative to each other. Each flash left one copy of the J, about 63 in all. The
movement went down, reversed at the corner, then went up and to the right.

Not established: what the lamp was, how long the exposure lasted, and that the
phone was in a pocket.

## Where a genetic search helped

It suits a few global settings with many false optima. It found a better camera
solution (3.6 px) than step-by-step fitting did with more freedom (8.2 px). It also
exploited the weak glow test, so each use needs a control that should fail.
