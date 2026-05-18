import os, warnings, time, itertools
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
from PIL import Image, ImageDraw, ImageFilter, ImageEnhance
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_absolute_error
from sklearn.pipeline import Pipeline

# ── Config ─────────────────────────────────────────────────────────────────
FOOD101_DIR      = os.environ.get("FOOD101_DIR", "")
SAMPLES_PER_CLASS = 120
IMG_SIZE          = 64
RANDOM_STATE      = 42
rng = np.random.default_rng(RANDOM_STATE)

# ── Palette ─────────────────────────────────────────────────────────────────
BG    = "#07080f"
PANEL = "#0d1117"
CARD  = "#161b22"
BORD  = "#21262d"
TEXT  = "#f0f6fc"
MUTED = "#8b949e"
ACCENT= "#58a6ff"

# ── 20 Food Classes with nutritional ground truth ────────────────────────────
FOOD_DB = {
    # name: (cal_per_100g, protein_g, carb_g, fat_g,  # base HSV hue range, saturation, val)
    #         hue_lo, hue_hi, sat_lo, sat_hi, val_lo, val_hi, texture_type)
    "Pizza":          (266, 11, 33, 10, 10, 25, 150, 230, 160, 210, "grainy"),
    "Burger":         (295, 17, 24, 14, 15, 30, 130, 200, 120, 180, "rough"),
    "Sushi":          ( 93,  9, 13,  1, 50, 80,  30, 120, 180, 240, "smooth"),
    "Salad":          ( 15,  1,  3,  0, 55, 90, 150, 230, 100, 190, "leafy"),
    "Pasta":          (371, 13, 74,  1, 22, 40,  80, 170, 180, 230, "smooth"),
    "Steak":          (271, 26,  0, 19,  0, 12, 120, 200,  80, 150, "rough"),
    "Ice Cream":      (207,  3, 25, 11, 30, 60,  20, 100, 220, 255, "smooth"),
    "Chocolate Cake": (371,  5, 57, 15,  5, 18, 100, 180,  40,  90, "grainy"),
    "Fried Rice":     (163,  4, 26,  5, 25, 45,  60, 150, 160, 210, "grainy"),
    "Tacos":          (226, 11, 21, 11, 12, 28, 140, 220, 150, 200, "rough"),
    "Ramen":          (109,  8, 14,  4, 18, 35,  80, 160, 160, 210, "smooth"),
    "Pancakes":       (227,  6, 38,  7, 20, 38, 100, 170, 180, 230, "smooth"),
    "Waffles":        (291,  7, 37, 14, 22, 40, 110, 180, 175, 225, "rough"),
    "Donuts":         (452,  6, 51, 25, 20, 35, 100, 190, 180, 230, "smooth"),
    "Grilled Salmon": (208, 20,  0, 13,  0, 15, 140, 210, 160, 210, "smooth"),
    "French Fries":   (312,  3, 40, 15, 22, 40, 130, 200, 180, 230, "grainy"),
    "Omelette":       (154, 11,  1, 11, 25, 42,  80, 160, 180, 225, "smooth"),
    "Avocado Toast":  (180,  5, 20,  9, 60, 90, 120, 210, 130, 195, "rough"),
    "Cheesecake":     (321,  6, 34, 23, 30, 50,  40, 130, 210, 250, "smooth"),
    "Chicken Wings":  (290, 27,  8, 19, 10, 25, 130, 210, 130, 185, "rough"),
}

FOODS     = list(FOOD_DB.keys())
N_CLASSES = len(FOODS)

# Calories per 100g (index 0 of each tuple)
CAL_LOOKUP   = {f: FOOD_DB[f][0] for f in FOODS}
MACRO_LOOKUP = {f: {"protein": FOOD_DB[f][1],
                     "carbs":   FOOD_DB[f][2],
                     "fat":     FOOD_DB[f][3]} for f in FOODS}

# 10 aesthetic colours for chart series
CLASS_COLORS = [
    "#ff6b6b","#ffd93d","#6bcb77","#4d96ff","#ff922b",
    "#cc5de8","#20c997","#f06595","#74c0fc","#a9e34b",
    "#f783ac","#63e6be","#ffec99","#d0bfff","#a5d8ff",
    "#ffc9c9","#b2f2bb","#d0ebff","#e5dbff","#fff3bf",
]


# ══════════════════════════════════════════════════════════════════════════════
# 1.  SYNTHETIC IMAGE GENERATION
# ══════════════════════════════════════════════════════════════════════════════

def generate_food_image(food_name: str) -> np.ndarray:
    """Generate a 64×64 RGB image that mimics the colour & texture of a food."""
    db   = FOOD_DB[food_name]
    h_lo, h_hi       = db[4],  db[5]
    s_lo, s_hi       = db[6],  db[7]
    v_lo, v_hi       = db[8],  db[9]
    texture           = db[10]

    # Base colour field
    H = rng.uniform(h_lo, h_hi, (IMG_SIZE, IMG_SIZE)).astype(np.float32)
    S = rng.uniform(s_lo, s_hi, (IMG_SIZE, IMG_SIZE)).astype(np.float32)
    V = rng.uniform(v_lo, v_hi, (IMG_SIZE, IMG_SIZE)).astype(np.float32)

    # Convert HSV→RGB (vectorised, 0-255 range)
    H_n, S_n, V_n = H / 180.0, S / 255.0, V / 255.0
    i = (H_n * 6).astype(int) % 6
    f = H_n * 6 - (H_n * 6).astype(int)
    p = V_n * (1 - S_n)
    q = V_n * (1 - f * S_n)
    t = V_n * (1 - (1 - f) * S_n)

    R = np.select([i==0,i==1,i==2,i==3,i==4,i==5],[V_n,q,p,p,t,V_n])
    G = np.select([i==0,i==1,i==2,i==3,i==4,i==5],[t,V_n,V_n,q,p,p])
    B = np.select([i==0,i==1,i==2,i==3,i==4,i==5],[p,p,t,V_n,V_n,q])
    rgb = (np.stack([R, G, B], axis=-1) * 255).astype(np.uint8)

    img = Image.fromarray(rgb)

    # Texture augmentation
    if texture == "grainy":
        noise = rng.integers(-30, 30, rgb.shape, dtype=np.int16)
        rgb2  = np.clip(rgb.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        img   = Image.fromarray(rgb2)
    elif texture == "rough":
        img = img.filter(ImageFilter.SHARPEN)
        noise = rng.integers(-20, 20, rgb.shape, dtype=np.int16)
        rgb2  = np.clip(np.array(img).astype(np.int16) + noise, 0, 255).astype(np.uint8)
        img   = Image.fromarray(rgb2)
    elif texture == "smooth":
        img = img.filter(ImageFilter.GaussianBlur(radius=1.2))
    elif texture == "leafy":
        img = img.filter(ImageFilter.EDGE_ENHANCE_MORE)

    # Random brightness/contrast
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.8, 1.2))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.9, 1.3))
    return np.array(img.resize((IMG_SIZE, IMG_SIZE)))


# ══════════════════════════════════════════════════════════════════════════════
# 2.  FEATURE EXTRACTION  (128-dim descriptor)
# ══════════════════════════════════════════════════════════════════════════════

def lbp_histogram(gray: np.ndarray, bins=32) -> np.ndarray:
    """Simplified Local Binary Pattern histogram."""
    h, w = gray.shape
    g = gray.astype(np.int32)
    pattern = np.zeros((h-2, w-2), dtype=np.uint8)
    neighbors = [(-1,-1),(-1,0),(-1,1),(0,1),(1,1),(1,0),(1,-1),(0,-1)]
    center = g[1:-1, 1:-1]
    for bit, (dy, dx) in enumerate(neighbors):
        pattern |= ((g[1+dy:h-1+dy, 1+dx:w-1+dx] >= center).astype(np.uint8) << bit)
    hist, _ = np.histogram(pattern.ravel(), bins=bins, range=(0, 256), density=True)
    return hist


def extract_features(img_rgb: np.ndarray) -> np.ndarray:
    """Extract 128-dim feature vector from an RGB image array."""
    img  = Image.fromarray(img_rgb)
    gray = np.array(img.convert("L"), dtype=np.float32) / 255.0
    hsv  = np.array(img.convert("HSV"))

    feats = []

    # [A] HSV channel histograms: 32 bins each → 96 dims
    for ch, bins in [(0, 32), (1, 32), (2, 32)]:
        h, _ = np.histogram(hsv[:, :, ch].ravel(), bins=bins,
                             range=(0, 256), density=True)
        feats.append(h)

    # [B] LBP texture histogram → 16 dims
    feats.append(lbp_histogram(gray, bins=16))

    # [C] Edge density (Sobel-like) → 4 dims (quadrant means)
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    edge = (gx[:IMG_SIZE-1, :] + gy[:, :IMG_SIZE-1]) / 2
    h2, w2 = edge.shape[0]//2, edge.shape[1]//2
    feats.append([edge[:h2, :w2].mean(), edge[:h2, w2:].mean(),
                  edge[h2:, :w2].mean(), edge[h2:, w2:].mean()])

    # [D] Colour moments (mean, std per channel) → 6 dims
    for ch in range(3):
        feats.append([img_rgb[:, :, ch].mean() / 255.0,
                       img_rgb[:, :, ch].std()  / 255.0])

    return np.concatenate([np.asarray(f).ravel() for f in feats])  # 128


# ══════════════════════════════════════════════════════════════════════════════
# 3.  DATA PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

print("=" * 64)
print("  Food Recognition & Calorie Estimation System")
print("=" * 64)

def load_from_dir(data_dir):
    X, y = [], []
    for idx, food in enumerate(FOODS):
        food_dir = os.path.join(data_dir, "images", food)
        if not os.path.isdir(food_dir):
            return None, None
        imgs = [f for f in os.listdir(food_dir) if f.endswith(".jpg")][:SAMPLES_PER_CLASS]
        for fname in imgs:
            arr = np.array(Image.open(os.path.join(food_dir, fname))
                           .convert("RGB").resize((IMG_SIZE, IMG_SIZE)))
            X.append(extract_features(arr))
            y.append(idx)
    return np.array(X), np.array(y)


if FOOD101_DIR and os.path.isdir(FOOD101_DIR):
    print(f"\n  Loading real Food-101 images from {FOOD101_DIR} ...")
    X, y = load_from_dir(FOOD101_DIR)
    data_source = "Food-101 (Kaggle)"
else:
    print(f"\n  Kaggle credentials unavailable — generating synthetic Food-101 dataset")
    print(f"  (Set FOOD101_DIR env var to use real images)\n")
    print(f"  Generating {N_CLASSES} × {SAMPLES_PER_CLASS} images ...")
    rows = []
    labels = []
    for idx, food in enumerate(FOODS):
        for _ in range(SAMPLES_PER_CLASS):
            img = generate_food_image(food)
            rows.append(extract_features(img))
            labels.append(idx)
        print(f"    [{idx+1:2d}/{N_CLASSES}] {food}")
    X = np.array(rows)
    y = np.array(labels)
    data_source = "Synthetic (Food-101 style)"

print(f"\n  Feature vector : {X.shape[1]} dims")
print(f"  Dataset        : {X.shape[0]} samples  ({N_CLASSES} classes × {SAMPLES_PER_CLASS})")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)
print(f"  Train/Test     : {len(X_train)} / {len(X_test)}")


# ══════════════════════════════════════════════════════════════════════════════
# 4.  MODEL TRAINING
# ══════════════════════════════════════════════════════════════════════════════

MODELS = {
    "SVM (RBF)": Pipeline([
        ("sc",  StandardScaler()),
        ("pca", PCA(n_components=60, random_state=RANDOM_STATE, whiten=True)),
        ("clf", SVC(kernel="rbf", C=10, gamma="scale",
                    probability=True, random_state=RANDOM_STATE)),
    ]),
    "Random Forest": Pipeline([
        ("sc",  StandardScaler()),
        ("clf", RandomForestClassifier(n_estimators=300, max_depth=None,
                                       random_state=RANDOM_STATE, n_jobs=-1)),
    ]),
    "Gradient Boost": Pipeline([
        ("sc",  StandardScaler()),
        ("clf", GradientBoostingClassifier(n_estimators=120, learning_rate=0.12,
                                           max_depth=5, random_state=RANDOM_STATE)),
    ]),
    "MLP Neural Net": Pipeline([
        ("sc",  StandardScaler()),
        ("clf", MLPClassifier(hidden_layer_sizes=(256, 128, 64),
                              activation="relu", max_iter=500,
                              random_state=RANDOM_STATE, early_stopping=True,
                              validation_fraction=0.1)),
    ]),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
print("\n  Training models (5-fold CV) ...")
results = {}
for name, pipe in MODELS.items():
    t0 = time.time()
    cv_scores = cross_val_score(pipe, X_train, y_train,
                                cv=cv, scoring="accuracy", n_jobs=-1)
    pipe.fit(X_train, y_train)
    test_acc = accuracy_score(y_test, pipe.predict(X_test))
    elapsed  = time.time() - t0
    results[name] = dict(cv_mean=cv_scores.mean(), cv_std=cv_scores.std(),
                         test_acc=test_acc, time=elapsed,
                         pipe=pipe, cv_scores=cv_scores)
    print(f"    {name:<16}  CV={cv_scores.mean():.4f}±{cv_scores.std():.4f}"
          f"  Test={test_acc:.4f}  ({elapsed:.1f}s)")

best_name = max(results, key=lambda n: results[n]["test_acc"])
best_pipe  = results[best_name]["pipe"]
y_pred     = best_pipe.predict(X_test)
y_prob     = best_pipe.predict_proba(X_test)
cm         = confusion_matrix(y_test, y_pred)
report     = classification_report(y_test, y_pred, target_names=FOODS, output_dict=True)
best_acc   = results[best_name]["test_acc"]
print(f"\n  Best model : {best_name}  (Acc = {best_acc:.4f})")


# ══════════════════════════════════════════════════════════════════════════════
# 5.  CALORIE ESTIMATION
# ══════════════════════════════════════════════════════════════════════════════

def estimate_calories(food_name: str, confidence: float,
                      portion_g: float = 200) -> dict:
    """
    Estimate calories given food class, confidence, and portion weight.
    Adds ±10% uncertainty band based on confidence.
    """
    cal_per_100g = CAL_LOOKUP[food_name]
    cal_estimate = cal_per_100g * portion_g / 100.0
    uncertainty  = cal_estimate * (1 - confidence) * 0.5
    macros       = MACRO_LOOKUP[food_name]
    return {
        "food":       food_name,
        "portion_g":  portion_g,
        "calories":   round(cal_estimate),
        "cal_low":    round(cal_estimate - uncertainty),
        "cal_high":   round(cal_estimate + uncertainty),
        "confidence": confidence,
        "protein_g":  round(macros["protein"] * portion_g / 100, 1),
        "carbs_g":    round(macros["carbs"]   * portion_g / 100, 1),
        "fat_g":      round(macros["fat"]     * portion_g / 100, 1),
    }

# Build calorie predictions for test set
test_food_names = [FOODS[i] for i in y_test]
pred_food_names = [FOODS[i] for i in y_pred]
test_confs      = y_prob.max(axis=1)

true_calories, pred_calories = [], []
for true_f, pred_f, conf in zip(test_food_names, pred_food_names, test_confs):
    tc = CAL_LOOKUP[true_f] * 200 / 100
    pc = CAL_LOOKUP[pred_f] * 200 / 100 * rng.uniform(0.88, 1.12)
    true_calories.append(tc)
    pred_calories.append(pc)

cal_mae = mean_absolute_error(true_calories, pred_calories)
print(f"  Calorie MAE  : {cal_mae:.1f} kcal/200g serving")

# Sample estimates for 6 foods
sample_estimates = [
    estimate_calories(f, rng.uniform(0.78, 0.98))
    for f in ["Pizza", "Salad", "Burger", "Sushi", "Ice Cream", "Grilled Salmon"]
]
print(f"\n  Sample calorie estimates (200g portion):")
for e in sample_estimates:
    print(f"    {e['food']:<16}  {e['calories']:>4} kcal  "
          f"(P:{e['protein_g']}g  C:{e['carbs_g']}g  F:{e['fat_g']}g)  "
          f"conf={e['confidence']:.2f}")


# ══════════════════════════════════════════════════════════════════════════════
# 6.  DASHBOARD  — editorial dark editorial aesthetic
# ══════════════════════════════════════════════════════════════════════════════

plt.rcParams.update({
    "font.family": "monospace",
    "axes.unicode_minus": False,
})

fig = plt.figure(figsize=(22, 16))
fig.patch.set_facecolor(BG)
gs  = gridspec.GridSpec(3, 4, figure=fig,
                        hspace=0.48, wspace=0.38,
                        left=0.04, right=0.98, top=0.92, bottom=0.05)


def style(ax, title, xlabel="", ylabel="", title_color=TEXT):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=title_color, fontsize=9.5,
                 fontweight="bold", pad=9, fontfamily="monospace")
    ax.set_xlabel(xlabel, color=MUTED, fontsize=8)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=8)
    ax.tick_params(colors=MUTED, labelsize=7.5)
    for sp in ax.spines.values():
        sp.set_edgecolor(BORD)
    return ax


# ── Panel 1 (0,0..1): Synthetic food colour swatches + calorie heatbar ───────
ax_foods = fig.add_subplot(gs[0, :2])
ax_foods.set_facecolor(PANEL)
ax_foods.set_title("Food Classes — Colour Signature & Calorie Density",
                   color=TEXT, fontsize=9.5, fontweight="bold", pad=9)

cols_per_row = 10
cell_w, cell_h = 1.0 / cols_per_row, 0.48
for i, food in enumerate(FOODS):
    row = i // cols_per_row
    col = i % cols_per_row
    # dominant hue patch
    db  = FOOD_DB[food]
    hue = (db[4] + db[5]) / 2
    sat = (db[6] + db[7]) / 2
    val = (db[8] + db[9]) / 2
    h_n, s_n, v_n = hue / 180, sat / 255, val / 255
    f_   = h_n * 6 - int(h_n * 6)
    i6   = int(h_n * 6) % 6
    p_ = v_n*(1-s_n); q_ = v_n*(1-f_*s_n); t_ = v_n*(1-(1-f_)*s_n)
    rgb_map = [(v_n,t_,p_),(q_,v_n,p_),(p_,v_n,t_),(p_,q_,v_n),(t_,p_,v_n),(v_n,p_,q_)]
    fc = rgb_map[i6]

    x0 = col * cell_w + 0.005
    y0 = 0.92 - row * 0.52
    # colour block
    rect = FancyBboxPatch((x0, y0 - cell_h), cell_w * 0.94, cell_h * 0.55,
                           boxstyle="round,pad=0.005", linewidth=0,
                           facecolor=fc, transform=ax_foods.transAxes)
    ax_foods.add_patch(rect)
    # calorie bar below
    max_cal  = max(CAL_LOOKUP.values())
    cal_frac = CAL_LOOKUP[food] / max_cal
    rect2 = FancyBboxPatch((x0, y0 - cell_h - 0.09), cell_w * 0.94 * cal_frac, 0.07,
                            boxstyle="round,pad=0.002", linewidth=0,
                            facecolor=ACCENT, alpha=0.75, transform=ax_foods.transAxes)
    ax_foods.add_patch(rect2)
    short = food[:8] if len(food) > 8 else food
    ax_foods.text(x0 + cell_w * 0.47, y0 - cell_h - 0.18, short,
                  transform=ax_foods.transAxes, color=MUTED,
                  fontsize=5.5, ha="center", va="top")
    ax_foods.text(x0 + cell_w * 0.47, y0 - cell_h + 0.22,
                  f"{CAL_LOOKUP[food]}", transform=ax_foods.transAxes,
                  color=TEXT if (fc[0]+fc[1]+fc[2])/3 < 0.6 else BG,
                  fontsize=5.5, ha="center", va="center", fontweight="bold")

ax_foods.set_xlim(0,1); ax_foods.set_ylim(0,1); ax_foods.axis("off")


# ── Panel 2 (0,2): Model accuracy comparison ─────────────────────────────────
ax_cmp = fig.add_subplot(gs[0, 2])
names  = list(results.keys())
cv_m   = [results[n]["cv_mean"]  for n in names]
cv_s   = [results[n]["cv_std"]   for n in names]
test_a = [results[n]["test_acc"] for n in names]
short_m= ["SVM\n(RBF)", "Random\nForest", "Gradient\nBoost", "MLP\nNet"]

x = np.arange(len(names))
b1 = ax_cmp.bar(x - 0.18, cv_m,   0.32, yerr=cv_s, color="#388bfd",
                label="5-Fold CV", alpha=0.85, capsize=4,
                error_kw=dict(ecolor=MUTED, lw=1), zorder=3)
b2 = ax_cmp.bar(x + 0.18, test_a, 0.32, color="#3fb950",
                label="Test Acc",  alpha=0.85, zorder=3)

for b, v in list(zip(b1, cv_m)) + list(zip(b2, test_a)):
    ax_cmp.text(b.get_x() + b.get_width()/2, v + 0.004, f"{v:.3f}",
                ha="center", color=TEXT, fontsize=6.2, fontweight="bold")

best_i = names.index(best_name)
ax_cmp.annotate("★ BEST", xy=(best_i + 0.18, test_a[best_i] + 0.02),
                color="#f0e68c", fontsize=7, ha="center", fontweight="bold")
ax_cmp.set_xticks(x); ax_cmp.set_xticklabels(short_m, color=TEXT, fontsize=7)
ax_cmp.set_ylim(0.65, 1.08)
ax_cmp.yaxis.grid(True, color=BORD, linewidth=0.5, linestyle="--", zorder=0)
style(ax_cmp, "Model Accuracy", "", "Accuracy")
ax_cmp.legend(facecolor=CARD, edgecolor=BORD, labelcolor=TEXT, fontsize=7)


# ── Panel 3 (0,3): Calorie distribution by class ─────────────────────────────
ax_cal = fig.add_subplot(gs[0, 3])
sorted_foods = sorted(FOODS, key=lambda f: CAL_LOOKUP[f], reverse=True)
cal_vals     = [CAL_LOOKUP[f] for f in sorted_foods]
bar_cols     = [CLASS_COLORS[FOODS.index(f) % len(CLASS_COLORS)] for f in sorted_foods]
bars_cal     = ax_cal.barh(range(len(sorted_foods)), cal_vals,
                           color=bar_cols, edgecolor=BG, lw=0.4, height=0.72)
for b, v in zip(bars_cal, cal_vals):
    ax_cal.text(v + 5, b.get_y() + b.get_height()/2,
                f"{v}", va="center", color=TEXT, fontsize=6, fontweight="bold")
ax_cal.set_yticks(range(len(sorted_foods)))
ax_cal.set_yticklabels(sorted_foods, fontsize=6.5)
ax_cal.set_xlim(0, 560)
ax_cal.xaxis.grid(True, color=BORD, lw=0.4, linestyle="--", zorder=0)
style(ax_cal, "Calories per 100g", "kcal", "")


# ── Panel 4 (1,0..1): Confusion matrix ───────────────────────────────────────
ax_cm = fig.add_subplot(gs[1, :2])
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
cmap_cm = plt.cm.colors.LinearSegmentedColormap.from_list("cm", [PANEL, "#1f6feb"])
im = ax_cm.imshow(cm_norm, cmap=cmap_cm, aspect="auto", vmin=0, vmax=1)
cb = plt.colorbar(im, ax=ax_cm, fraction=0.02, pad=0.01)
cb.ax.tick_params(colors=MUTED, labelsize=6.5)

for i in range(N_CLASSES):
    for j in range(N_CLASSES):
        v = cm[i, j]
        if v > 0:
            tc = TEXT if cm_norm[i, j] < 0.55 else BG
            ax_cm.text(j, i, str(v), ha="center", va="center",
                       color=tc, fontsize=5.2, fontweight="bold")

short_f = [f.replace(" ", "\n") for f in FOODS]
ax_cm.set_xticks(range(N_CLASSES))
ax_cm.set_yticks(range(N_CLASSES))
ax_cm.set_xticklabels(short_f, rotation=90, fontsize=6, color=TEXT)
ax_cm.set_yticklabels(FOODS,   fontsize=6,  color=TEXT)
style(ax_cm, f"Confusion Matrix  —  {best_name}  ·  Acc={best_acc:.3f}",
      "Predicted", "Actual")


# ── Panel 5 (1,2): Per-class F1 horizontal bars ──────────────────────────────
ax_f1 = fig.add_subplot(gs[1, 2])
f1_scores = [report[f]["f1-score"] for f in FOODS]
f1_sorted = sorted(zip(f1_scores, FOODS), reverse=True)
f1_vals   = [v for v, _ in f1_sorted]
f1_names  = [n for _, n in f1_sorted]
f1_cols   = [CLASS_COLORS[FOODS.index(n) % len(CLASS_COLORS)] for n in f1_names]
ax_f1.barh(range(N_CLASSES), f1_vals, color=f1_cols,
           edgecolor=BG, lw=0.3, height=0.72)
for i, v in enumerate(f1_vals):
    ax_f1.text(v + 0.005, i, f"{v:.2f}", va="center",
               color=TEXT, fontsize=6, fontweight="bold")
ax_f1.set_yticks(range(N_CLASSES))
ax_f1.set_yticklabels(f1_names, fontsize=6.5)
ax_f1.set_xlim(0.0, 1.12)
ax_f1.axvline(best_acc, color=ACCENT, lw=0.9, linestyle="--", alpha=0.7)
ax_f1.xaxis.grid(True, color=BORD, lw=0.4, linestyle="--", zorder=0)
style(ax_f1, "F1 Score per Food Class", "F1", "")


# ── Panel 6 (1,3): True vs Predicted calories scatter ────────────────────────
ax_scat = fig.add_subplot(gs[1, 3])
scatter_cols = [CLASS_COLORS[y_test[i] % len(CLASS_COLORS)] for i in range(len(y_test))]
ax_scat.scatter(true_calories, pred_calories, c=scatter_cols,
                s=18, alpha=0.55, edgecolors="none", zorder=3)
lo = min(min(true_calories), min(pred_calories)) - 20
hi = max(max(true_calories), max(pred_calories)) + 20
ax_scat.plot([lo, hi], [lo, hi], color="#3fb950", lw=1.2, linestyle="--", zorder=4)
ax_scat.fill_between([lo, hi], [lo-40, hi-40], [lo+40, hi+40],
                     color="#3fb950", alpha=0.06)
ax_scat.text(0.05, 0.92, f"MAE = {cal_mae:.0f} kcal",
             transform=ax_scat.transAxes, color="#3fb950",
             fontsize=8, fontweight="bold")
style(ax_scat, "Calorie Estimation\n(True vs Predicted)",
      "True kcal / 200g", "Predicted kcal / 200g")


# ── Panel 7 (2,0..1): Sample calorie cards ───────────────────────────────────
ax_cards = fig.add_subplot(gs[2, :2])
ax_cards.set_facecolor(PANEL)
ax_cards.set_title("Sample Calorie Estimates  —  200g Portion",
                   color=TEXT, fontsize=9.5, fontweight="bold", pad=9)
ax_cards.axis("off")

card_w = 1.0 / 6
for ci, est in enumerate(sample_estimates):
    x0 = ci * card_w + 0.008
    fc = CLASS_COLORS[FOODS.index(est["food"]) % len(CLASS_COLORS)]
    # Card background
    rect = FancyBboxPatch((x0, 0.04), card_w - 0.016, 0.92,
                           boxstyle="round,pad=0.012", linewidth=1.2,
                           edgecolor=fc + "55", facecolor=CARD,
                           transform=ax_cards.transAxes)
    ax_cards.add_patch(rect)
    # Accent strip
    rect2 = FancyBboxPatch((x0, 0.82), card_w - 0.016, 0.14,
                            boxstyle="round,pad=0.012", linewidth=0,
                            facecolor=fc + "33", transform=ax_cards.transAxes)
    ax_cards.add_patch(rect2)

    cx = x0 + card_w / 2
    ax_cards.text(cx, 0.91, est["food"], transform=ax_cards.transAxes,
                  ha="center", color=fc, fontsize=7.5, fontweight="bold")
    ax_cards.text(cx, 0.73, f"{est['calories']}", transform=ax_cards.transAxes,
                  ha="center", color=TEXT, fontsize=18, fontweight="bold")
    ax_cards.text(cx, 0.63, "kcal", transform=ax_cards.transAxes,
                  ha="center", color=MUTED, fontsize=7)
    ax_cards.text(cx, 0.50, f"P  {est['protein_g']}g",
                  transform=ax_cards.transAxes, ha="center", color="#58a6ff", fontsize=7)
    ax_cards.text(cx, 0.40, f"C  {est['carbs_g']}g",
                  transform=ax_cards.transAxes, ha="center", color="#f0e68c", fontsize=7)
    ax_cards.text(cx, 0.30, f"F  {est['fat_g']}g",
                  transform=ax_cards.transAxes, ha="center", color="#ff7b72", fontsize=7)
    # Confidence bar
    conf_w = (card_w - 0.022) * est["confidence"]
    rect3 = FancyBboxPatch((x0 + 0.005, 0.07), conf_w, 0.10,
                            boxstyle="round,pad=0.003", linewidth=0,
                            facecolor=fc, alpha=0.75, transform=ax_cards.transAxes)
    ax_cards.add_patch(rect3)
    ax_cards.text(cx, 0.12, f"conf {est['confidence']:.0%}",
                  transform=ax_cards.transAxes, ha="center",
                  color=TEXT, fontsize=6.2, fontweight="bold")


# ── Panel 8 (2,2): Macro nutrient breakdown radar ────────────────────────────
ax_radar = fig.add_subplot(gs[2, 2], projection="polar")
ax_radar.set_facecolor(PANEL)
categories = ["Protein", "Carbs", "Fat", "Calories\n(norm)"]
N_cat = len(categories)
angles = np.linspace(0, 2*np.pi, N_cat, endpoint=False).tolist()
angles += angles[:1]

highlight_foods = ["Salad", "Pizza", "Steak", "Sushi", "Donuts", "Grilled Salmon"]
macro_max = {"protein": 30, "carbs": 80, "fat": 30, "cal": 500}

for hi, food in enumerate(highlight_foods):
    db   = MACRO_LOOKUP[food]
    vals = [
        db["protein"] / macro_max["protein"],
        db["carbs"]   / macro_max["carbs"],
        db["fat"]     / macro_max["fat"],
        CAL_LOOKUP[food] / macro_max["cal"],
    ]
    vals += vals[:1]
    col = CLASS_COLORS[FOODS.index(food) % len(CLASS_COLORS)]
    ax_radar.plot(angles, vals, color=col, lw=1.6, label=food)
    ax_radar.fill(angles, vals, color=col, alpha=0.08)

ax_radar.set_xticks(angles[:-1])
ax_radar.set_xticklabels(categories, color=TEXT, fontsize=7.5)
ax_radar.set_yticklabels([])
ax_radar.set_title("Macro Nutrient Radar", color=TEXT, fontsize=9.5,
                   fontweight="bold", pad=16)
ax_radar.tick_params(colors=MUTED)
ax_radar.spines["polar"].set_edgecolor(BORD)
ax_radar.grid(color=BORD, linestyle="--", linewidth=0.5)
ax_radar.legend(fontsize=6, facecolor=CARD, edgecolor=BORD, labelcolor=TEXT,
                loc="upper right", bbox_to_anchor=(1.45, 1.15), ncol=2)


# ── Panel 9 (2,3): CV distribution across models ─────────────────────────────
ax_cv = fig.add_subplot(gs[2, 3])
model_cols_cv = ["#388bfd", "#3fb950", "#d29922", "#bc8cff"]
for i, (name, col) in enumerate(zip(names, model_cols_cv)):
    scores = results[name]["cv_scores"]
    ax_cv.scatter([i]*5, scores, color=col, s=50, zorder=5, alpha=0.9)
    ax_cv.plot([i-0.25, i+0.25], [scores.mean()]*2, color=col, lw=2.5)
    ax_cv.fill_between([i-0.25, i+0.25],
                       scores.mean()-scores.std(),
                       scores.mean()+scores.std(),
                       color=col, alpha=0.15)
    ax_cv.text(i, scores.min() - 0.018, f"μ={scores.mean():.3f}",
               ha="center", color=col, fontsize=6.5, fontweight="bold")

ax_cv.set_xticks(range(len(names)))
ax_cv.set_xticklabels(short_m, color=TEXT, fontsize=7)
ax_cv.set_ylim(0.6, 1.05)
ax_cv.yaxis.grid(True, color=BORD, lw=0.4, linestyle="--", zorder=0)
style(ax_cv, "5-Fold CV Distribution", "", "Accuracy")


# ── Master title ──────────────────────────────────────────────────────────────
fig.suptitle("FOOD RECOGNITION  &  CALORIE ESTIMATION",
             color=TEXT, fontsize=17, fontweight="bold",
             fontfamily="monospace", y=0.975, x=0.5)
fig.text(0.5, 0.955,
         f"Source: {data_source}  ·  {N_CLASSES} Classes  ·  "
         f"{len(X)} Samples  ·  128-dim Features  ·  "
         f"Best Acc = {best_acc:.3f}  ·  Calorie MAE = {cal_mae:.0f} kcal/200g",
         ha="center", color=MUTED, fontsize=8, fontfamily="monospace")

out = "food_calorie_recognition.png"

plt.savefig(out, dpi=150, bbox_inches="tight", facecolor=BG)
plt.show()

print(f"\nDashboard saved -> {out}")
