# AZ4C Campus Assignment, Level 3: Empty Shelf Detection

Welcome. This is the Level 3 problem of AZ4C's campus drive (computer vision). It should take **about 10 to 12
hours**, and you have **3 days** to submit it. You only need free tools: Python 3.10 or newer, Git, a GitHub account,
and (if you want to train a model) a free Google Colab GPU.

> **Keep the `shelf` folder and its function names as they are.** Our hidden tests run your code through
> them, so a renamed or moved folder can't be graded. Add your own files and modules around them. We grade
> one problem: if you started another level first, delete that level's folder before you hand in.

## The business

Nimbus Mart is a (fictional) supermarket chain. When a shelf goes empty, customers walk away and the sale is lost.
Today a person walks the aisles twice a day to spot gaps. Nimbus Mart has put a fixed camera in front of each shelf
bay and wants a restock list from the photos, like this:

```
Aisle 4, bay 2, shelf 2: 3 gaps, restock Biscuits
```

## The problem

Each photo shows one bay with 3 or 4 shelves. There are 6 products (all fictional brands): **Biscuits, Cereal,
Juice, Soap, Noodles, Tea**. Each has its own pack size and colours. A **gap** is one empty facing: the space where
one pack should stand. The photos are not perfect: the light changes, one side can be darker, there can be a shadow,
price tags hide the bottom of some packs, and there is blur, noise and JPEG compression.

The **planogram** says which product belongs on which part of each shelf. You use it to turn gaps into the list.

## Research first (15 points)

Before you build, compare **two** ways to detect the packs and the gaps, and write it up in `RESEARCH.md` (one page).
Some options:

- a small pretrained **YOLO** model (for example YOLOv8n or YOLO11n from Ultralytics), fine-tuned on your images in
  free Google Colab;
- a **torchvision** detector (for example Faster R-CNN with a MobileNet backbone), fine-tuned the same way;
- **classical computer vision** with numpy and Pillow: colours, edges, the empty back of the shelf, the pack sizes.

Say what you compared, what you chose and why, how many images you labelled or used, and one number that shows it
works: the **mAP@0.5** on images you kept aside. Explain mAP in your own words (what IoU 0.5 means, and what
precision and recall are).

These photos are synthetic, so they are simpler than real store photos. A careful classical method can do well here.
Whatever you choose, tell us what would change on real photos.

## Get started

```bash
python data/generate.py --me your.email@example.com   # use the email your invitation was sent to
pip install -r requirements.txt
python -m pytest            # the sample tests: they fail until you write your code
```

`generate.py` makes **your own** photos in `data/shelves/` (about 30 seconds, about 30 MB):

| File | What it is |
| --- | --- |
| `images/shelf_0001.jpg` ... | 300 photos, 640x480 |
| `labels/shelf_0001.txt` ... | YOLO labels: `class_id cx cy w h` (0 to 1) |
| `labels.json` | the same boxes in pixels: `{"shelf_0001.jpg": [{"label": "Tea", "box": [x1, y1, x2, y2]}]}` |
| `planogram.json` | for each photo: the location and, per shelf, its rows (`y1`, `y2`) and sections (`x1`, `x2`, product) |
| `restock.txt` | the right restock list for these 300 photos (made from the true boxes) |
| `data.yaml`, `train.txt`, `val.txt` | ready for Ultralytics: first 250 photos to train, last 50 to check |

Every student gets different photos, so please use your invitation email: we make new photos from it to check your
work. Don't commit `data/shelves/` (it is in `.gitignore`). In Colab, clone your repo and run `generate.py` there.

## Part A: detect (required)

Write `detect(image_path)` in `shelf/detector.py`. It returns every pack and every gap in one photo:

```python
[{"label": "Biscuits", "box": [x1, y1, x2, y2], "score": 0.93}, {"label": "gap", "box": [...], "score": 0.81}, ...]
```

The docstring is the exact contract. If you train a model, keep the weights in your repo (under 50 MB) and load them
in `detect()`, so it runs offline on our machine. It must handle 50 photos in under 30 minutes on a CPU.

## Part B: the restock list (required)

Write `restock(detections_by_image, planogram)` in `shelf/restock.py`. It places each gap on its shelf and section
and returns lines like `"Aisle 4, bay 2, shelf 2: 3 gaps, restock Biscuits"`. The docstring gives the exact rules.

Write **your own tests** in `tests/` for the cases you found tricky. We read them.

## Licences (all free for this assignment)

- Ultralytics YOLO: **AGPL-3.0**. Fine for a student assignment; a company would need a commercial licence or would
  have to publish its code.
- torchvision: **BSD-3-Clause**. Free to use, including in products.
- numpy, Pillow, pytest: permissive open-source licences.

Say in `RESEARCH.md` which licence your choice has and what it would mean for Nimbus Mart.

## Deliverables

1. A **public GitHub repository** with your code, your tests, `RESEARCH.md`, and this README with the "Your notes"
   section filled in.
2. A **video of at most 5 minutes** (screen and voice): run your code on a few photos, show the restock list, and
   explain one design choice in your own words. Upload it unlisted to YouTube, Loom or Google Drive.

Use the submit link in your invitation email to send us both links before the deadline.

## How we score

| Part | Points |
| --- | --- |
| Hidden checks on 50 new photos made for you: detect runs (5), mAP@0.5 (20), gap count per shelf (10), restock list from true boxes (5), restock list from your own detections (10). Scored in steps, so partial work earns partial points | 50 |
| `RESEARCH.md` | 15 |
| Video | 15 |
| Code quality | 10 |
| Your own tests | 5 |
| README and AI note | 5 |
| Level 3 bonus | +10 |

AI tools (ChatGPT, Copilot and others) are allowed. Be honest about how you used them: it counts. Working code you
understand beats clever code you can't explain. Good luck.

 

## Your notes

### How to run
    python -m venv venv
    venv\Scripts\activate          (Mac/Linux: source venv/bin/activate)
    pip install -r requirements.txt
    python data/generate.py --me <invitation email>
    python -m pytest

- `detect()` (shelf/detector.py) loads `shelf/weights/best.pt`, a YOLOv8n model I fine-tuned, and runs offline on CPU in about 0.05 s per photo.
- `restock()` (shelf/restock.py) is plain Python: it finds each gap's centre, places it on a shelf and section using the planogram, and writes the lines.
- Training (Colab, T4 GPU, about 2.5 minutes):
  `yolo detect train data=data/shelves/data.yaml model=yolov8n.pt imgsz=640 epochs=40 batch=16`
- Measuring: `evaluate_yolo.py` (YOLO), `evaluate_classical.py` and `time_classical.py` (the classical baseline in `shelf/classical.py`). The numbers are in RESEARCH.md.

### What was hard
My first approach was classical computer vision (shelf-back colour, ledges, empty stretches). It worked on one photo, but the wall colour, lighting and ledge colour change in every photo, and each fix broke another photo. It ended at precision 0.57 and recall 0.55 for gaps, so I switched to YOLOv8n, which reached mAP@0.5 of 0.996. The hardest parts were separating a ledge from a wall in shadow, and making my evaluation honest (counting the gaps on shelves my code never found).

### What I would improve
- Check the 15 shelves where the gap count was wrong, and tighten the gap boxes (gap mAP@0.5-0.95 is 0.822, my lowest).
- Test on a third set of photos I never used, because I used the 50 kept-aside photos to pick the best epoch.
- Try real store photos with glare, angles and overlapping packs.
- Check a torchvision detector (BSD licence) so Nimbus Mart would not need a commercial YOLO licence.

### How I used AI tools
I used a chat assistant (Claude) throughout the assignment.

**What it helped with**
- Explaining the task, the scoring and the planogram, and planning the steps.
- First drafts of `restock()`, the helpers in `shelf/classical.py`, my tests, the evaluation scripts (`evaluate_classical.py`, `evaluate_yolo.py`, `time_classical.py`), the demo scripts (`view_detections.py`, `print_restock.py`) and `detect()`.
- Debugging errors, and drafting the structure of RESEARCH.md and these notes.

**What I did myself**
- Set up the repo and environment, generated my data, and ran every command and test.
- Looked at the photos, the colour masks and the pixel values to understand what a gap looks like.
- Trained YOLOv8n on Colab, read the results, and decided to switch from the classical method to YOLO because of my own measured numbers.
- Wrote my own tests, checked the results against `restock.txt`, and ran a fresh-clone test.

**Where the AI's suggestions were wrong, and how I caught it**
- The first colour rule for the shelf back only worked on the first photo, and my evaluation on 50 other photos showed precision 0.32 and recall 0.08.
- Two versions of the shelf-row finder broke other photos, which my diagnostic script showed.
- One evaluation script counted shelves wrongly (it printed 110/50 shelves), so I fixed the counting.

 
