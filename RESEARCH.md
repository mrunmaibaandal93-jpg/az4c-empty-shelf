# Research note (one page)

## 1. The question

Which way of finding packs and gaps in Nimbus Mart's shelf photos should we use, and does it work?

## 2. What I compared

| | Option A: Classical CV | Option B: YOLOv8n (fine-tuned) |
| --- | --- | --- |
| How it works (2 lines) | Learns the shelf-back colour of each photo, finds the ledges, then treats stretches of bare shelf-back as gaps sized like the neighbouring packs. | Small pretrained detector, fine-tuned to find the 6 products and "gap" as a 7th class. |
| Where it ran (CPU, Colab GPU) | CPU (laptop) | Trained on Colab T4 GPU, runs on CPU |
| Images used to train or tune | Rules built by looking at 1 photo, then tuned on the 50 kept-aside photos | 250 photos |
| Images kept aside to check | 50 (the last 50) | 50 (the same ones) |
| Time to train or tune | About 2 hours of manual rule tuning | About 2.5 minutes (40 epochs) |
| mAP@0.5 on the kept-aside images | Not measured: it finds gaps only, not products | 0.996 overall, 0.971 for gaps |
| Gap count right, per shelf (%) | 71% | 91% (159 of 174 shelves) |
| Time per photo | X s | 0.05 s |
| Licence | Permissive (numpy, Pillow) | AGPL-3.0 (Ultralytics) |

Classical method, gaps only: precision 0.57, recall 0.55.

## 3. What I chose and why

I chose YOLOv8n. Colours, wall and ledges change from photo to photo, and my rules kept breaking on new lighting (for example a ledge the same colour as the wall). The trained model learned the look of packs and gaps directly, scored far higher, and trained in minutes. I kept the classical code as a baseline. Weakness: one wrong shelf row broke all the gaps on that photo.
A company using YOLO in a product would need a commercial Ultralytics licence or would have to publish its own code, while the classical method has no such condition.

## 4. mAP in my own words

_What IoU 0.5 means, what precision and recall are, and how mAP puts them together. 3 to 5 lines._
IoU is the overlap between a predicted box and the true box divided by their combined area, and at 0.5 a box counts as correct if it overlaps at least half. Precision is the share of predicted boxes that were correct, and recall is the share of true objects that were found. mAP@0.5 plots precision against recall for each class as the confidence cutoff changes, takes the area under that curve (average precision), and averages it over all classes.

## 5. One number that shows it works

mAP@0.5 of 0.996 (0.971 for gaps) on 50 photos I did not train on; gap count right on 91% of shelves, and 153 of 168 restock lines match the true list.


## 6. What would change on real store photos

These photos are synthetic: flat colours, straight camera and sharp edges. Real photos have perspective, glare, reflections, packs leaning or overlapping, and many more products. I would train on real labelled photos of each shelf bay, add augmentation (brightness, blur, angle), and check the model on a different store. Limitation: I used the 50 kept-aside photos to pick the best training epoch, so a third untouched set would be a fairer test.

## 7. Sources

_Links you used (docs, papers, tutorials)._
- Ultralytics YOLO documentation: https://docs.ultralytics.com
- Ultralytics licence (AGPL-3.0): https://www.ultralytics.com/license
