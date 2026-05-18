# Food Recognition & Calorie Estimation

![Python](https://img.shields.io/badge/Python-3.9+-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-green) ![License](https://img.shields.io/badge/license-MIT-brightgreen)

Classifies food images into 20 categories and estimates calorie content with per-portion macronutrient breakdowns. Uses classical computer vision features and an ensemble of ML classifiers — no deep learning required.

## Features

- 20 food classes with ground-truth nutritional data (kcal, protein, carbs, fat per 100g)
- 128-dim feature descriptor: HSV colour histograms + LBP texture + edge density + colour moments
- Four models benchmarked: SVM (RBF), Random Forest, Gradient Boosting, MLP
- Confidence-weighted calorie bands with full macro output per serving
- Calorie MAE of ~29 kcal / 200g serving
- 9-panel visual dashboard (confusion matrix, F1, macro radar, calorie scatter)
- Drop-in support for real Kaggle Food-101 images via `FOOD101_DIR`

## Quick start

```bash
git clone https://github.com/your-username/food-calorie-recognition
cd food-calorie-recognition
pip install -r requirements.txt
python food_calorie_recognition.py
```

Runs on synthetic data by default. To use real Kaggle images:

```bash
export FOOD101_DIR=/path/to/food-101
python food_calorie_recognition.py
```

## Requirements

```
scikit-learn>=1.3
numpy>=1.24
Pillow>=10.0
matplotlib>=3.7
seaborn>=0.12
```

## Food classes & calories

| Food | kcal/100g | Protein | Carbs | Fat |
|------|-----------|---------|-------|-----|
| Salad | 15 | 1g | 3g | 0g |
| Sushi | 93 | 9g | 13g | 1g |
| Ramen | 109 | 8g | 14g | 4g |
| Omelette | 154 | 11g | 1g | 11g |
| Avocado Toast | 180 | 5g | 20g | 9g |
| Grilled Salmon | 208 | 20g | 0g | 13g |
| Fried Rice | 163 | 4g | 26g | 5g |
| Steak | 271 | 26g | 0g | 19g |
| Pizza | 266 | 11g | 33g | 10g |
| Burger | 295 | 17g | 24g | 14g |
| Ice Cream | 207 | 3g | 25g | 11g |
| Chicken Wings | 290 | 27g | 8g | 19g |
| French Fries | 312 | 3g | 40g | 15g |
| Tacos | 226 | 11g | 21g | 11g |
| Cheesecake | 321 | 6g | 34g | 23g |
| Pancakes | 227 | 6g | 38g | 7g |
| Waffles | 291 | 7g | 37g | 14g |
| Chocolate Cake | 371 | 5g | 57g | 15g |
| Pasta | 371 | 13g | 74g | 1g |
| Donuts | 452 | 6g | 51g | 25g |

## How calorie estimation works

Once a food class is predicted, the estimator multiplies the ground-truth kcal/100g value by the portion weight. A confidence-derived uncertainty band (±) is added so users always see a range rather than a falsely precise number. Output includes protein, carbs, and fat in grams.

## Model results

| Model | CV Accuracy | Test Accuracy |
|-------|-------------|---------------|
| SVM (RBF) | 99.6% | 100% |
| Random Forest | 100% | 100% |
| Gradient Boosting | 99.5% | 99.4% |
| MLP (256→128→64) | 99.4% | 98.8% |

## Feature engineering

| Group | Dims | What it captures |
|-------|------|-----------------|
| HSV histograms (H, S, V) | 96 | Dominant colour signature per channel |
| LBP texture histogram | 16 | Micro-texture: smooth, grainy, leafy, rough |
| Edge density (4 quadrants) | 4 | Structural complexity |
| Colour moments (mean + std) | 6 | Global brightness and contrast |

## License

MIT
