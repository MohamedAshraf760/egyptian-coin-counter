# Egyptian Currency Coin Counter & Sorter

Counts and classifies scattered Egyptian coins (25 PT, 50 PT, and 1 EGP) from a single overhead photo using Gaussian blur, Hough Circle Transform, ISO/IEC 7810 ID-1 card calibration (85.60 x 53.98 mm), and an optional HSV saturation check to separate bimetallic 1 EGP coins from legacy 2005 brass 50 PT coins. Built as an explainable classical computer vision pipeline for CSE381 at MSA University.

![demo](assets/demo.jpg)

## Result
<!-- Replace X with your actual Colab test numbers before committing -->
Count accuracy: X/15 coins across 3 test photos | Total value: X.XX / 13.75 EGP | Calibration scale: X.XX px/mm

## How to run
```bash
git clone [https://github.com/](https://github.com/)<username>/egyptian-coin-counter.git
cd egyptian-coin-counter
pip install -r requirements.txt
python main.py --image assets/sample_coins.jpg --mode card
```
Enable the bimetallic 25 mm color check (prints `sat_delta` per coin):
```bash
python main.py --image assets/sample_coins.jpg --mode card --color-check
```
Reference-coin fallback (no card — place a 1 EGP coin on the far left):
```bash
python main.py --image assets/sample_coins.jpg --mode coin --ref-coin-mm 25
```

## Reference Specifications
* ISO/IEC 7810 ID-1 card: 85.60 × 53.98 mm
* 25 PT (nickel-plated steel): 21 mm
* 50 PT, small type (2007+, magnetic, brass-plated steel): 23 mm
* 50 PT, large type (2005, non-magnetic, brass): 25 mm
* 1 EGP (2005–2026, bimetallic): 25 mm (brass-plated steel center in nickel-plated steel ring; 2005 non-magnetic: brass center in copper-nickel ring)

## What I learned
Initial Canny-based reference-card detection broke on the closest overhead photo because sharp woven desk-mat texture disrupted the card contour. Switching to Otsu thresholding with morphological open/close cleanup and aspect-ratio scoring resolved card detection across camera heights while keeping Canny as a fallback.

## Built with
Python · OpenCV · NumPy

## License
MIT
