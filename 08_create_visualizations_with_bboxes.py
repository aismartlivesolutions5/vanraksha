import os
import numpy as np
import rasterio
from rasterio.windows import Window
from PIL import Image, ImageDraw, ImageFont
import cv2

# ========= CONFIG =========
BASE_DIR = "AOI_outputs"

STACK_TIF = os.path.join(BASE_DIR, "stack_prepost_10band_AOI.tif")
PROB_TIF = os.path.join(BASE_DIR, "pred_change_prob.tif")
MASK_TIF = os.path.join(BASE_DIR, "pred_change_mask.tif")

OUT_DIR = os.path.join(BASE_DIR, "visualizations")
os.makedirs(OUT_DIR, exist_ok=True)

# Visualization parameters
DOWNSAMPLE = 4  # Reduce image size for faster processing
MIN_BBOX_AREA = 50  # Minimum pixels for bounding box
BBOX_COLOR = (255, 0, 0)  # Red
BBOX_THICKNESS = 2

print("="*70)
print("CREATING VISUALIZATIONS WITH BOUNDING BOXES")
print("="*70)

# ========= HELPER FUNCTIONS =========
def normalize_band(band):
    """Normalize band to 0-255 for visualization"""
    band = band.astype(np.float32)
    p2, p98 = np.percentile(band[band > 0], (2, 98))
    band = np.clip(band, p2, p98)
    band = ((band - p2) / (p98 - p2) * 255).astype(np.uint8)
    return band

def create_rgb_composite(stack, pre=True):
    """Create RGB composite from stack (bands 1,2,3 for visual)"""
    if pre:
        # PRE: bands 0,1,2 (assuming B,G,R order, adjust if needed)
        r = normalize_band(stack[2])  # Red
        g = normalize_band(stack[1])  # Green
        b = normalize_band(stack[0])  # Blue
    else:
        # POST: bands 4,5,6
        r = normalize_band(stack[6])  # Red
        g = normalize_band(stack[5])  # Green
        b = normalize_band(stack[4])  # Blue
    
    return np.stack([r, g, b], axis=-1)

def find_bounding_boxes(mask):
    """Find bounding boxes around detected encroachment regions"""
    # Find connected components
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    
    boxes = []
    for i in range(1, num_labels):  # Skip background (label 0)
        area = stats[i, cv2.CC_STAT_AREA]
        if area < MIN_BBOX_AREA:
            continue
        
        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        
        boxes.append({
            'bbox': (x, y, x+w, y+h),
            'area': area,
            'centroid': (int(centroids[i][0]), int(centroids[i][1]))
        })
    
    # Sort by area (largest first)
    boxes.sort(key=lambda x: x['area'], reverse=True)
    return boxes

def draw_bboxes(image, boxes, color=(255, 0, 0), thickness=2, show_labels=True):
    """Draw bounding boxes on image"""
    img = Image.fromarray(image)
    draw = ImageDraw.Draw(img)
    
    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = box['bbox']
        
        # Draw rectangle
        draw.rectangle([x1, y1, x2, y2], outline=color, width=thickness)
        
        # Draw label
        if show_labels:
            label = f"#{idx+1}: {box['area']}px"
            # Simple text without font (PIL default)
            draw.text((x1+5, y1+5), label, fill=color)
    
    return np.array(img)

# ========= MAIN VISUALIZATION =========
print("\n1. Loading data...")
with rasterio.open(STACK_TIF) as src:
    # Downsample for faster processing
    stack = src.read(out_shape=(
        src.count,
        src.height // DOWNSAMPLE,
        src.width // DOWNSAMPLE
    ))

with rasterio.open(PROB_TIF) as src:
    prob = src.read(1, out_shape=(
        src.height // DOWNSAMPLE,
        src.width // DOWNSAMPLE
    ))

with rasterio.open(MASK_TIF) as src:
    mask = src.read(1, out_shape=(
        src.height // DOWNSAMPLE,
        src.width // DOWNSAMPLE
    ))

print(f"   Image size (downsampled): {mask.shape}")
print(f"   Detection pixels: {mask.sum()}")

# ========= CREATE COMPOSITES =========
print("\n2. Creating RGB composites...")
pre_rgb = create_rgb_composite(stack, pre=True)
post_rgb = create_rgb_composite(stack, pre=False)

# Save original images
Image.fromarray(pre_rgb).save(os.path.join(OUT_DIR, "01_pre_2020.png"))
Image.fromarray(post_rgb).save(os.path.join(OUT_DIR, "02_post_2024.png"))
print("   ✅ Saved PRE and POST images")

# ========= FIND BOUNDING BOXES =========
print("\n3. Detecting bounding boxes...")
boxes = find_bounding_boxes(mask.astype(np.uint8))
print(f"   Found {len(boxes)} encroachment regions")

if len(boxes) > 0:
    print(f"   Largest region: {boxes[0]['area']} pixels")
    print(f"   Top 5 regions: {[b['area'] for b in boxes[:5]]}")

# ========= CREATE OVERLAY WITH BBOXES =========
print("\n4. Creating visualizations with bounding boxes...")

# 4a. POST image with red overlay and bounding boxes
post_with_overlay = post_rgb.copy()
overlay = np.zeros_like(post_rgb)
overlay[mask > 0] = [255, 0, 0]  # Red overlay
post_with_overlay = cv2.addWeighted(post_with_overlay, 0.7, overlay, 0.3, 0)
post_with_bboxes = draw_bboxes(post_with_overlay, boxes[:20])  # Top 20 boxes
Image.fromarray(post_with_bboxes).save(os.path.join(OUT_DIR, "03_detection_with_bboxes.png"))
print("   ✅ Saved detection with bounding boxes")

# 4b. Probability heatmap
prob_colored = (prob * 255).astype(np.uint8)
prob_colored = cv2.applyColorMap(prob_colored, cv2.COLORMAP_JET)
prob_colored = cv2.cvtColor(prob_colored, cv2.COLOR_BGR2RGB)
prob_with_bboxes = draw_bboxes(prob_colored, boxes[:20])
Image.fromarray(prob_with_bboxes).save(os.path.join(OUT_DIR, "04_probability_heatmap.png"))
print("   ✅ Saved probability heatmap")

# 4c. Side-by-side comparison
h, w = pre_rgb.shape[:2]
comparison = np.zeros((h, w*2, 3), dtype=np.uint8)
comparison[:, :w] = pre_rgb
comparison[:, w:] = post_with_bboxes
Image.fromarray(comparison).save(os.path.join(OUT_DIR, "05_before_after_comparison.png"))
print("   ✅ Saved before/after comparison")

# 4d. Detection only (white on black)
detection_viz = np.zeros((h, w, 3), dtype=np.uint8)
detection_viz[mask > 0] = [255, 255, 255]
detection_with_bboxes = draw_bboxes(detection_viz, boxes[:20], color=(0, 255, 0))
Image.fromarray(detection_with_bboxes).save(os.path.join(OUT_DIR, "06_detection_only.png"))
print("   ✅ Saved detection-only view")

# ========= CREATE SUMMARY REPORT =========
print("\n5. Creating summary report...")
report_lines = [
    "="*70,
    "FOREST ENCROACHMENT DETECTION REPORT",
    "="*70,
    "",
    f"Analysis Period: 2020 -> 2024",
    f"Total Forest Area Analyzed: {mask.shape[0] * mask.shape[1] * (DOWNSAMPLE**2)} pixels",
    f"Detection Method: AI U-Net Model (60% accuracy)",
    "",
    "DETECTION SUMMARY:",
    f"  Total encroachment pixels detected: {mask.sum():,}",
    f"  Number of distinct regions: {len(boxes)}",
    "",
    "TOP 10 LARGEST ENCROACHMENT SITES:",
]

for idx, box in enumerate(boxes[:10], 1):
    area_px = box['area']
    # Approximate hectares (assuming 2.5m resolution * downsample factor)
    area_ha = (area_px * (2.5 * DOWNSAMPLE)**2) / 10000
    cx, cy = box['centroid']
    report_lines.append(f"  {idx:2d}. Area: {area_px:6,} pixels (~{area_ha:.2f} ha) at position ({cx}, {cy})")

report_lines.extend([
    "",
    "FILES CREATED:",
    "  01_pre_2020.png - Forest in 2020 (baseline)",
    "  02_post_2024.png - Forest in 2024 (current)",
    "  03_detection_with_bboxes.png - Detected encroachment with bounding boxes",
    "  04_probability_heatmap.png - AI confidence heatmap (red=high confidence)",
    "  05_before_after_comparison.png - Side-by-side PRE vs POST",
    "  06_detection_only.png - Detected areas only (white on black)",
    "",
    "BOUNDING BOX LEGEND:",
    "  Red boxes = Detected encroachment regions",
    "  Numbers show detection order (largest first)",
    "  Box size indicates extent of encroachment",
    "",
    "="*70,
])

report_path = os.path.join(OUT_DIR, "DETECTION_REPORT.txt")
with open(report_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(report_lines))

print("   ✅ Saved detection report")

# Print summary to console
print("\n" + "="*70)
print("✅ VISUALIZATION COMPLETE!")
print("="*70)
print(f"\nAll files saved to: {OUT_DIR}")
print(f"\nDetected {len(boxes)} encroachment regions")
if len(boxes) > 0:
    print(f"Largest region: {boxes[0]['area']:,} pixels")
print("\nGenerated files:")
print("  - 01_pre_2020.png")
print("  - 02_post_2024.png")
print("  - 03_detection_with_bboxes.png **")
print("  - 04_probability_heatmap.png **")
print("  - 05_before_after_comparison.png **")
print("  - 06_detection_only.png")
print("  • DETECTION_REPORT.txt")
print("="*70)
print("\nOpen the files to see encroachment with bounding boxes!")