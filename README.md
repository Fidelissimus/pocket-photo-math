# Pocket photo

A phone took a photo by accident inside a pocket. It was
[posted on r/Weird](https://www.reddit.com/r/Weird/comments/1qp10g3/wife_took_this_photo_in_her_pocket_accidentally/)
by u/No_Lynx3928. This project draws that photo
again from formulas and **319 numbers**. The photo itself holds 9.4 million.

![The photo next to the picture drawn from the formulas](docs/photo_vs_math.png)

## What the photo shows

The picture looks like a grid on the left and contour lines on the right. It is
neither. It is **one J-shaped light recorded 63 times while it moves**. The rungs and
the steep lines on the left are two ends of the same curves.

The likely cause is a light that flickers while the phone moves during a single
exposure. That is an inference from the geometry, not something the image proves.
[docs/FINDINGS.md](docs/FINDINGS.md) covers the evidence.

![One curve, all 63, the glow, the result](docs/how_it_works.png)

## The formulas

Everything is in one readable file, [pocket_photo/formula.py](pocket_photo/formula.py).
It needs only NumPy, also runs when copied elsewhere, and never opens the photo:

    python pocket_photo/formula.py picture.png

| Step | Formula | Numbers |
|---|---|---|
| Path of the tip | integral of a velocity that changes three times | 16 |
| Shape of the J | integral of its direction, a polynomial in time and distance | 101 |
| Line | light falling off with distance from the curve | 15 |
| Glow | 24 soft spots riding on the J, summed over all flashes, plus haze | 171 |
| Gap in the recording | flashes missing between two curved fronts | 13 |
| Film | `F (1 − e^−light)`, so bright areas saturate | 3 |

Lines and glow come from the same movement and share the gap.

## How close the match is

SSIM 0.922, PSNR 23.5 dB. The lines are 0.86 px (RMS) from the photo's.

An earlier version reached 0.980 and 35.2 dB, but with 59,304 numbers, most of them a
table of the glow that explained nothing.

Where the formulas differ visibly from the photo:

- The dark seam in the glow is fainter, and fine streaks in the glow are missing.
- Some line ends near the bottom corner bend slightly or fade at a different place.
- The faint ghost lines, the pale outline on the left and pixel noise are left out.

## All commands

Requires Python 3.11 or newer and NumPy.

    python -m pocket_photo render --scale 2    # draw the picture at twice the size
    python -m pocket_photo compare             # measure the match against the photo
    python -m pocket_photo measure             # trace the photo (about 11 minutes)
    python -m pocket_photo fit                 # refit the numbers (about 27 minutes)
    python -m unittest

`measure` writes a large temporary file to `output/`. `fit` reads it and rewrites the
numbers in `formula.py`, improving the present glow; `--restart` starts the glow from
random spots. Drawing needs neither.

## Structure

| Part | Responsibility |
|---|---|
| `formula.py` | The formulas, their numbers, and drawing |
| `fitting` | From measurements to the numbers of the formulas |
| `analysis`, `model`, `rendering` | From the photo to measurements |
| `imaging`, `evaluation` | PNG files, filters, similarity |

`analysis/observations.py` holds strand positions read off the photo by eye. They
tell the tracer which line is which; the geometry itself is measured from the
photo. For that reason `measure` works only with this photo.

## Credits

The photo (`photo.png`) is by u/No_Lynx3928 and belongs to its author. The code was
written with Claude Code.
