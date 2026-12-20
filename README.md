# Egyptian Currency Coin Counter & Sorter

Counts and classifies scattered Egyptian coins (25 PT, 50 PT, and 1 EGP) from a single overhead photo using Gaussian blur, Hough Circle Transform, ISO/IEC 7810 ID-1 card calibration (85.60 × 53.98 mm), and an optional HSV saturation check to separate bimetallic 1 EGP coins from legacy 2005 brass 50 PT coins. Built as a single-file, explainable classical computer vision pipeline for CSE381 at MSA University.

![demo](assets/demo.jpg)

## Results

**Overall:** **15/15 coins (100%)** | **13.75 / 13.75 EGP** (`0.00 EGP` error) across 3 test photos at 3 camera heights (`otsu` card detection succeeded on 3/3 images).

| Test Image | Ground Truth | Detected | Value (Pred / Actual) | Scale (`px/mm`) | Card Method | Measured Diameters (`mm`) | `sat_delta` Range |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| `same_denom.jpg` | 4 × `1 EGP` | 4/4 | `4.00 / 4.00 EGP` | `5.15` | `otsu` | `24.02–25.74` | `+36.0` to `+80.0` |
| `scattered_8coins.jpg` | 8 × `1 EGP` | 8/8 | `8.00 / 8.00 EGP` | `6.19` | `otsu` | `24.11–25.47` | `+32.0` to `+83.0` |
| `single_each.jpg` | 1 × `1 EGP`, 1 × `50 PT`, 1 × `25 PT` | 3/3 | `1.75 / 1.75 EGP` | `7.72` | `otsu` | `25.52` (`1 EGP`), `23.25` (`50 PT`), `20.58` (`25 PT`) | `+47.0` (`1 EGP`), `+2.0` (`50 PT`), `+9.0` (`25 PT`) |
| **Total** | **15 coins** | **15/15** | **`13.75 / 13.75 EGP`** | — | **3/3 `otsu`** | — | — |

**Per-denomination summary (`--color-check` diagnostics):**
* **1 EGP** (nominal `25 mm`, 13 coins): mean `24.99 mm` (range `24.02–25.74 mm`, max `|error|` `0.98 mm`); `sat_delta` `+32.0` to `+83.0` (all above the `+18.0` threshold).
* **50 PT** (nominal `23 mm`, 1 coin): `23.25 mm` (`+0.25 mm` error); `sat_delta` `+2.0`.
* **25 PT** (nominal `21 mm`, 1 coin): `20.58 mm` (`-0.42 mm` error); `sat_delta` `+9.0`.

*(Note: `--color-check` was tested on 1 EGP, small 50 PT, and 25 PT coins; a legacy 2005 large brass 50 PT coin was not available during testing.)*

## How to run
```bash
git clone [https://github.com/](https://github.com/)<MohamedAshraf760>/egyptian-coin-counter.git
cd egyptian-coin-counter
pip install -r requirements.txt
python coin_counter.py --image assets/sample_coins.jpg --mode card
```
Enable the bimetallic 25 mm color check (prints `sat_delta` per coin):
```bash
python coin_counter.py --image assets/sample_coins.jpg --mode card --color-check
```
Reference-coin fallback (no card — place a 1 EGP coin on the far left):
```bash
python coin_counter.py --image assets/sample_coins.jpg --mode coin --ref-coin-mm 25
```

## Reference Specifications
* ISO/IEC 7810 ID-1 card: `85.60 × 53.98 mm`
* 25 PT (nickel-plated steel): `21 mm`
* 50 PT, small type (2007–2025, magnetic, brass-plated steel): `23 mm`
* 50 PT, large type (2005, non-magnetic, brass): `25 mm`
* 1 EGP (2005–2026, magnetic, bimetallic — brass-plated steel center in nickel-plated steel ring; 2005 non-magnetic — brass center in copper-nickel ring): `25 mm`

## What I learned
Initial Canny-based reference-card detection failed on the closest overhead photo (`single_each.jpg`, `7.72 px/mm`) because sharp woven desk-mat texture disrupted the card contour. Switching to Otsu thresholding with morphological open/close cleanup and aspect-ratio scoring detected the card across all three camera heights, and the calibrated `1 EGP` diameters averaged `24.99 mm` — though the lowest reading (`24.02 mm`) sat just `0.02 mm` above the `24.0 mm` bin boundary, showing how sensitive single-plane calibration is to slight tilt.

## Built with
Python · OpenCV `5.1.0` · NumPy `2.4.6`

## License
MIT
