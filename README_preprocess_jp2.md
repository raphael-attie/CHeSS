# How Helioviewer preprocesses AIA FITS data before writing jp2 files

This note documents where the FITS to JPEG2000 preprocessing lives in the
[Helioviewer-Project](https://github.com/Helioviewer-Project) GitHub organization, what it does to
AIA images (193 Å in particular), and how it changed over time. It was researched on 2026-12-15.

Two kinds of evidence are used and kept apart below:

- **Code**: the [`jp2gen`](https://github.com/Helioviewer-Project/jp2gen) repository, cited at commit
  [`54c72d5`](https://github.com/Helioviewer-Project/jp2gen/tree/54c72d5651fbd60d46c695cc954012915eda5914)
  (current `master`) or at the historical commit named in the text.
- **Headers**: the XML header embedded in each jp2 file, which records the program and parameter file
  that wrote it. Headers were sampled through the Helioviewer API (`getClosestImage` then
  `getJP2Header`, `sourceId=11` for AIA 193).

## Short answer

- The code is in `jp2gen`, under
  [`idl/sdo/aia/`](https://github.com/Helioviewer-Project/jp2gen/tree/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia).
  It is IDL, and it is run at LMSAL (Lockheed), not at Helioviewer. Helioviewer receives finished jp2 files.
- Since 2011-01-31 an AIA 193 jp2 pixel is
  `byte = BYTSCL(log10(clip(DN / EXPTIME, 20, 2500)))`, with a fixed range, so
  byte 0 is 20 DN/s or less and byte 255 is 2500 DN/s or more.
- Before 2011-01-31 (which covers all of 2010) a different routine was used: **no exposure
  normalization**, clip to `[0, 5500]` raw DN, and a `log10` byte scaling whose lower bound floats
  with each frame. This is the likely reason the 2010 AIA 193 jp2 files look washed out.
- There is no degradation correction, no PSF deconvolution and no flat-fielding in this code at any
  time. The input FITS files are already calibrated to level 1.5 upstream (level 1 for the very first day).

## Where the code is

| What | File |
| --- | --- |
| Converter used 2011-01-31 to 2025-09-10 | [`idl/sdo/aia/hv_aia_list2jp2_gs2.pro`](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hv_aia_list2jp2_gs2.pro) |
| Its per-wavelength parameters (version 5.0) | [`idl/sdo/aia/hvs_version5_aia.pro`](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hvs_version5_aia.pro) |
| Converter used in 2010 and January 2011 | [`idl/sdo/aia/hv_aia_list2jp2_gs.pro`](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hv_aia_list2jp2_gs.pro) |
| Its per-wavelength parameters (version 1.0) | [`idl/sdo/aia/hvs_default_aia.pro`](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hvs_default_aia.pro) |
| Explanation of why SDO has its own single-file converter | [`idl/sdo/readme.txt`](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/readme.txt) |
| Intermediate parameter sets tried in January 2011, never seen in production headers | `hvs_version2_aia.pro`, `hvs_version3_aia.pro`, `hvs_version4_aia.pro`, `hvs_version6_aia.pro` in the same directory |

Other repositories in the organization were checked and do not hold AIA preprocessing:
[`fits2img`](https://github.com/Helioviewer-Project/fits2img) is the C converter derived from the
PROBA-2/SWAP pipeline, and `hvJP2K` holds JPEG2000 tools rather than FITS scaling.

`jp2gen` was developed on Launchpad (Bazaar) and imported to git. The AIA files sat under `sdo/aia/`
until [`265e76a`](https://github.com/Helioviewer-Project/jp2gen/commit/265e76a) (2011-03-28) and were
re-added under `idl/sdo/aia/` in
[`cd50b47`](https://github.com/Helioviewer-Project/jp2gen/commit/cd50b479eab77240fd9d1370f4ccfbe1d63cc704)
(2011-04-01), so `git log --follow` stops there. To see the early history, query the old path:
`git log -- sdo/aia/hv_aia_list2jp2_gs2.pro`.

## The current pipeline (2011-01-31 onward)

Line numbers refer to
[`hv_aia_list2jp2_gs2.pro` at `54c72d5`](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hv_aia_list2jp2_gs2.pro).

1. **Read the FITS file** with SolarSoft `read_sdo` (line
   [75](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hv_aia_list2jp2_gs2.pro#L75)).
   No `aia_prep` call is made here. The file is already level 1.5 when it arrives: the embedded
   headers carry `LVL_NUM = 1.5`. The jp2 is written 10 to 30 minutes after the observation
   (compare `DATE-OBS` with the creation time in `HV_COMMENT`), so the input is the near-real-time
   product, not the definitive level 1 series.
2. **Exposure normalization** (lines
   [145-146](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hv_aia_list2jp2_gs2.pro#L145-L146)):
   `img = img * dataExptime / EXPTIME`. In version 5.0 `dataExptime = 1.0` for every channel, so the
   image becomes DN/s.
3. **Anchor pixels** (lines
   [148-155](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hv_aia_list2jp2_gs2.pro#L148-L155)):
   `img[0,0] = 0` and `img[0,1] = 500000` (`fixedImageValue`). After clipping these two pixels equal
   `dataMin` and `dataMax`, which forces `BYTSCL` to use the same range for every frame. Without them
   `BYTSCL` would stretch between each frame's own minimum and maximum.
4. **Clip** (line
   [167](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hv_aia_list2jp2_gs2.pro#L167)):
   `img = (img > dataMin) < dataMax`.
5. **Transfer function and byte scaling** (lines
   [169-180](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hv_aia_list2jp2_gs2.pro#L169-L180)):
   `dataScalingType` selects linear (0), `sqrt` (1) or `log10` (3), then `BYTSCL(..., /NAN)` maps
   the result to 0..255. AIA 171 is a special case with its own hard-coded formula (lines
   [157-161](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hv_aia_list2jp2_gs2.pro#L157-L161)).
6. **Write the jp2** with IDL's `IDLffJPEG2000` (lines
   [372-381](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hv_aia_list2jp2_gs2.pro#L372-L381)):
   8 bit greyscale, `bit_rate = [0.5, 0.01]`, 8 quality layers, 8 decomposition levels, `RPCL`
   progression. At 0.5 bits per pixel this is lossy compression. The full FITS header is embedded as XML,
   plus a `<helioviewer>` block naming the program and parameter file. The colour table is applied
   later by the viewer, not stored in the file.

### Parameters for AIA 193

From
[`hvs_version5_aia.pro` lines 113-125](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hvs_version5_aia.pro#L113-L125):

```idl
b.details[3].dataMin = 20.0
b.details[3].dataMax = 2500.0
b.details[3].dataScalingType = 3   ; log10
b.details[3].dataExptime = 1.0
b.details[3].fixedImageValue = [0,500000]
```

So, for 193:

```
x    = clip(DN / EXPTIME, 20, 2500)                       [DN/s]
byte = floor(255.9999 * (log10(x) - log10(20)) / (log10(2500) - log10(20)))
```

and approximately, going back, `DN/s ≈ 20 * 125^(byte / 255)`. The inverse is only approximate
because of the 8 bit quantization and the lossy compression, and it says nothing about values
outside 20 to 2500 DN/s.

A check on a local file, `AIA_193_20180407.jp2`: the pixel at IDL position `[0,1]` (second row from
the bottom, first column) reads 249 and its neighbours read 0 to 2, which is the 255 anchor after
lossy compression, and 38% of the pixels are exactly 0 (off-limb and dark pixels at or below 20 DN/s).

### Version 5.0 parameters for all channels

Read from
[`hvs_version5_aia.pro`](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hvs_version5_aia.pro).
All values apply after dividing by the exposure time (DN/s).

| Channel | dataMin | dataMax | Scaling |
| --- | --- | --- | --- |
| 94 | 0.1 | 30 | log10 |
| 131 | 0.7 | 500 | log10 |
| 171 | special case: `BYTSCL(((img-5)>.1)^.5<40>1)` | | sqrt |
| **193** | **20** | **2500** | **log10** |
| 211 | 7 | 1500 | log10 |
| 304 | 0.8 | 250 | log10 |
| 335 | 0.4 | 80 | log10 |
| 1600 | 20 | 400 | log10 |
| 1700 | 220 | 5000 | sqrt |
| 4500 | 4000 | 20000 | log10 |

## The 2010 pipeline (first light to 2011-01-31)

Line numbers refer to
[`hv_aia_list2jp2_gs.pro` at `54c72d5`](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hv_aia_list2jp2_gs.pro).
The file has had no content change since its first appearance in git
([`359fe56`](https://github.com/Helioviewer-Project/jp2gen/commit/359fe56), 2010-09-24).

1. Read with `readfits` (line
   [66](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hv_aia_list2jp2_gs.pro#L66)).
2. **No exposure normalization.** There is no reference to `EXPTIME` anywhere in the file.
3. Clip (line
   [121](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hv_aia_list2jp2_gs.pro#L121)):
   `img = (img > dataMin) < dataMax`.
4. Scale (lines
   [123-131](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hv_aia_list2jp2_gs.pro#L123-L131)):
   `BYTSCL(alog10(img), /NAN)` for 193, with no anchor pixels.

The 193 parameters, from
[`hvs_default_aia.pro` lines 96-105](https://github.com/Helioviewer-Project/jp2gen/blob/54c72d5651fbd60d46c695cc954012915eda5914/idl/sdo/aia/hvs_default_aia.pro#L96-L105),
are `dataMin = 0.0`, `dataMax = 5500.0`, `dataScalingType = 3`, in raw DN.

### Why this gives washed-out images

This part is my reading of the code. It has not been measured against FITS data here.

- **The dark end is not pinned.** Clipping at 0 and taking `log10` gives `-Inf` for every pixel at
  or below 0. `BYTSCL` with `/NAN` ignores those, so the lower bound of the stretch becomes the
  `log10` of the smallest positive value in that frame. For integer data that is 1 DN, so the byte
  range covers 1 to 5500 DN, about 3.7 decades, where version 5.0 covers 20 to 2500 DN/s, about 2.1
  decades. If the level 1.5 input is floating point, the smallest positive value can be far below
  1 DN, which stretches the range further and makes it change from frame to frame.
- **The corona sits in the upper half of the byte range.** With a lower bound of 1 DN, a coronal
  hole pixel at 30 DN/s in a 2.9 s exposure (87 DN) maps to byte 132, and quiet Sun at 150 DN/s
  (435 DN) maps to byte 180. Under version 5.0 the same pixels map to bytes 21 and 106. Dark regions
  come out mid-grey and the contrast between coronal holes and quiet Sun is about halved.
- **Brightness follows the exposure time.** The 193 exposure in the sampled 2010 headers is
  1.02 s (2010-06-02), 2.90 s (2010-06-18, 2010-10-01) and 2.00 s (2010-07-31, 2010-12-15). Because
  nothing divides by `EXPTIME`, the same Sun gives different byte values on those dates.
- **The upper bound is a raw DN value.** 5500 DN is 1900 DN/s at 2.9 s but 5400 DN/s at 1.02 s.

These files cannot be inverted to DN/s exactly, because the per-frame lower bound is not recorded
in the header.

## Timeline for AIA 193, from the embedded headers

Each boundary was found by bisection on the `HV_COMMENT` program name, to within about an hour,
assuming a single change inside each interval. The files on the server could be reprocessed in the
future, so recheck a header before relying on a date.

| Observation dates | Written at | Program | Parameter file | Input level | Notes |
| --- | --- | --- | --- | --- | --- |
| before 2010-06-02 | | | | | Nothing in the archive. The closest image to 2010-05-15 is 2010-06-02 00:05:32. |
| 2010-06-02 | NASA-GSFC | `hv_aia_list2jp2_gs` | `hvs_default_aia.pro` 1.0 | 1 | Level 1, so not yet rotated, rescaled or centred. Exposure 1.02 s. Written on 2010-06-25. |
| 2010-06-18 to about 2010-06-22 | LMSAL | `HV_WRITE_JP2_LWG` | `hvs_default_aia.pro` 1.0 | 1.5 | The scaling applied before this writer is not identifiable from the repository. |
| 2010-06-23 to 2011-01-31 03:15 UT | LMSAL | `hv_aia_list2jp2_gs` | `hvs_default_aia.pro` 1.0 | 1.5 | The 2010 pipeline above. |
| 2011-01-31 03:59 UT to 2025-09-10 19:16 UT | LMSAL | `hv_aia_list2jp2_gs2` | `hvs_version5.pro` 5.0 | 1.5 | The current pipeline above. |
| from 2025-09-10 19:55 UT | LMSAL | `hv_aia_list2jp2_dev` | `hvs_version5.pro` 5.0 | 1.5 | This program is **not in the GitHub repository**. The parameter file name is unchanged, but I could not check the code. |

The copy running at LMSAL is not the tip of `master`. Its headers report
"revision number: 84 [2011/01/10]" together with the `hvs_version5.pro` / `5.0` labels, which
`hvs_version5_aia.pro` only gained in
[`51c0e4a`](https://github.com/Helioviewer-Project/jp2gen/commit/51c0e4ae07ee1b851dd3764f48acd9c441a10193)
(2011-01-26, "change to AIA writing code requested by Greg"). The headers also lack the
`HV_IMG_DMIN`, `HV_IMG_DMAX` and `HV_IMG_FUNCTION` tags added in
[`61fc151`](https://github.com/Helioviewer-Project/jp2gen/commit/61fc151055a7e8e9b9f2880cf3e8a37de0b71d71)
(2011-02-07). So production matches the repository state at `51c0e4a`. The scaling steps and the
193 parameters are identical between `51c0e4a` and `master`. Lossless compression was added to
the repository later
([`70df248`](https://github.com/Helioviewer-Project/jp2gen/commit/70df24803ceb471465845ef8adcc8c657e1f24e4),
2011-12-16, `hvs_version6_aia.pro`) but version 6 never appears in the sampled headers.

### How the scaling was developed (December 2010 to February 2011)

| Commit | Date | Change |
| --- | --- | --- |
| [`eea43cd`](https://github.com/Helioviewer-Project/jp2gen/commit/eea43cd3fa717e9b10a36fc99c13cd9817f1adfa) | 2010-12-06 | "AIA improvements" to `hv_aia_list2jp2_gs2.pro` |
| [`08a203c`](https://github.com/Helioviewer-Project/jp2gen/commit/08a203c2057f1c552c2797476e0b0d30685d2657) | 2011-01-06 | `hvs_version5_aia.pro` created |
| [`41effc9`](https://github.com/Helioviewer-Project/jp2gen/commit/41effc9839c9af774cc47063214530bb2ecabe13) | 2011-01-06 | Scaling now follows LMSAL's `aia_fits2jpeg.pro` |
| [`ed41b61`](https://github.com/Helioviewer-Project/jp2gen/commit/ed41b61958240a1a57ab78e7efc5a9b72a79a7ce) | 2011-01-07 | "fully implemented the scaling of aia_fits2jpeg.pro" |
| [`83f36a9`](https://github.com/Helioviewer-Project/jp2gen/commit/83f36a93985714eb5ec0b66ff9c1c7166c4ec200) | 2011-01-10 | Hard-coded revision number 84 for systems without Bazaar |
| [`51c0e4a`](https://github.com/Helioviewer-Project/jp2gen/commit/51c0e4ae07ee1b851dd3764f48acd9c441a10193) | 2011-01-26 | `readfits` replaced by `read_sdo`; parameter file labelled 5.0 |
| [`61fc151`](https://github.com/Helioviewer-Project/jp2gen/commit/61fc151055a7e8e9b9f2880cf3e8a37de0b71d71) | 2011-02-07 | Scaling limits and function written to the jp2 header |

The model was the scaling used for LMSAL's "Sun Today" images, quoted in a comment at the top of
`hv_aia_list2jp2_gs2.pro` as of
[`51c0e4a`](https://github.com/Helioviewer-Project/jp2gen/blob/51c0e4ae07ee1b851dd3764f48acd9c441a10193/sdo/aia/hv_aia_list2jp2_gs2.pro#L8-L19).
For 193 that comment reads `bytscl(alog10((image*(2.99950/exptime)>120<11000)))`, which is 40 to
3667 DN/s. Version 5.0 uses the same form with wider limits at the dark end (20 to 2500 DN/s).

## What the pipeline does not do

- **No degradation correction.** Nothing in `idl/sdo/aia/` reads the AIA response tables or applies
  a time-dependent factor. A fixed `[20, 2500]` DN/s window on a channel whose sensitivity declines
  means the same Sun slowly gets darker in the jp2 files over the mission. `calibrate_jp2.py` in
  this repository exists to correct for that.
- **No level 1 to level 1.5 step.** Registration (rotation, plate scale, centring) is done upstream
  at LMSAL before the converter sees the file.
- **No per-image contrast adaptation** after 2011-01-31. Before that date the stretch adapts to
  each frame, as described above.

## What this means for CHeSS

- AIA 193 jp2 files from 2011-01-31 onward share one photometric mapping and can be compared with
  each other, apart from the uncorrected instrument degradation.
- AIA 193 jp2 files from 2010-06-02 to 2011-01-31 use a different, frame-dependent mapping. They
  should not be mixed with later files without re-stretching, and where photometry matters it is
  safer to start from the FITS data for that period.
- To tell which pipeline wrote a file, read `HV_HVS_DETAILS_FILENAME` and the program name in
  `HV_COMMENT` from its header: `hvs_default_aia.pro` means the 2010 pipeline and `hvs_version5.pro`
  means the current one.
