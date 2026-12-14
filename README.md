# Canadian Coin Counter (MIE1517 project)

Take one phone photo of Canadian coins, find every coin, name it, and add up the total value.

* Stage 1: YOLO26s finds the coins (trained on public Roboflow data, then fine-tuned on 32 of my own phone photos).
* Stage 2: ResNet18 names each coin crop, with an extra `other` class for foreign coins.
* Result on 22 new phone photos: exact total in 31.8% of photos (baseline 27.3%), mean error $0.26 (baseline $0.41).

## Files

| File | What it does |
|---|---|
| `final_report.ipynb` / `final_report.html` | **the final report**: the whole project step by step |
| `progress_report.ipynb` | data cleaning (5 Roboflow data sets -> `Data/coins_clean`) and the baseline YOLO |
| `label_my_photos.ipynb` | semi-automatic labels for my 40 new photos (YOLO boxes + ResNet + my counts) |
| `finetune_yolo.ipynb`, `two_stage.ipynb` | the working notebooks behind Sections 4-6 of the final report |
| `runs/` | trained weights: baseline YOLO, fine-tuned YOLO, ResNet18 `setting0.pt` (the chosen setting) + training logs |

## How to run

1. Download `MIE1517_coin_data.zip` from the Release of this repository (576 MB) and unzip it next to the notebooks: it makes the `Data` folder (cleaned public data, my 40 training photos, my 22 test photos, coin crops). GPS data was removed from my photos.
2. Install: Python 3.11, `torch` 2.14 + `torchvision` 0.29 (CUDA), `ultralytics==8.4.213`, `opencv-python`, `scikit-learn`, `scipy`, `pandas`, `matplotlib`.
3. Open `final_report.ipynb` and run all cells. If a weight file in `runs/` exists, its training is skipped.

Raw data sets (Roboflow Universe):
[Canadian Coins](https://universe.roboflow.com/ryan-hu-j7q6o/canadian-coins),
[Coin Counter](https://universe.roboflow.com/matthew-zhao-u0az9/coin-counter-wq0v5),
[Change Counter](https://universe.roboflow.com/golden-gorillas-batch-c/change-counter),
[Candian Coins Detector](https://universe.roboflow.com/nixart-dgty6/candian-coins-detector),
[CoinXMLtoYOLO](https://universe.roboflow.com/coincounter-gkud0/coinxmltoyolo).
