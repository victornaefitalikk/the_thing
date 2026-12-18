# Virtual: Fatal Error reference

Source: `virtual_fatal_error.mp4`

- Duration: 11.833 seconds
- Resolution: 3840x2160
- Source frame rate: 30 FPS
- Source frames: 355
- Exact frame archive: GitHub Actions workflow `Extract Virtual Fatal Error reference frames`
- Extraction: every source frame, timestamped JPEGs, `FRAME_INDEX.csv`, and 4x4 contact sheets

## Visual timeline

| Source frames | Time | Observed phase |
|---|---:|---|
| 0-26 | 0.000-0.867s | Normal game scene and HUD before the reveal star forms |
| 27-117 | 0.900-3.900s | Bright white star over a dark, low-detail, star-speckled background; some small player/status icons remain visible at the left |
| 118-137 | 3.933-4.567s | Short blue/red star pulses; the dark background tint follows the same color |
| 138-207 | 4.600-6.900s | Blue star holds over a dark blue-tinted background |
| 208-227 | 6.933-7.567s | Short green/blue star pulses; the background tint follows these changes |
| 228-297 | 7.600-9.900s | Star holds green |
| 298-301 | 9.933-10.033s | Background flashes red while the star remains green |
| 302-304 | 10.067-10.133s | Background returns green while the star remains green |
| 305 onward | 10.167s onward | Reveal transitions back to the normal game scene and HUD |

Times are frame-index divided by 30; boundaries are approximate where the visual transition spans multiple frames.

## Recognition guidance

1. Use the star's silhouette as the spatial anchor. Search the usable window rather than assuming the star is exactly centered, and track the detected box as it moves or blends into the background.
2. Measure the star core and the surrounding background independently. Do not classify the dark background by comparing its raw RGB brightness to the bright star palette; use its hue/chroma instead.
3. Preserve the order: white hold, coupled blue/red pulses, blue/green star phase, long green-star hold, then the late red-to-green background flash while the star stays green.
4. Capture at a cadence fast enough to preserve the brief pulses. The former 210ms sampling interval can skip transitions that last around 100ms; the reveal/VFE path now samples at 50ms.
5. The Roll button is not a required trigger. The star-on-obscured-background cutscene is the primary trigger; the remaining HUD/player icons do not invalidate the reveal.

The frame archive is an inspection/reference artifact, not a set of 355 independent aura templates. Detection should use the star template plus ordered star/background color measurements.
