import os
import glob
import numpy as np
import rasterio
from rasterio.windows import Window
from tqdm import tqdm
import torch
import torch.nn as nn

# ========= CONFIG =========
BASE_DIR = "."  # Current directory

# Find the stack file
STACK_TIF = "AOI_outputs\\stack_prepost_10band_AOI.tif"
MODEL_PTH = "models\\unet_best_v2.pth"
OUT_PROB  = "AOI_outputs\\pred_change_prob.tif"
OUT_MASK  = "AOI_outputs\\pred_change_mask.tif"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TILE   = 512
THRESH = 0.5
BAND_SCALE = 10000.0

print("="*70)
print("AI INFERENCE - FOREST ENCROACHMENT DETECTION")
print("="*70)
print(f"Device: {DEVICE}")
print(f"Stack: {STACK_TIF}")
print(f"Model: {MODEL_PTH}")
print("="*70)

# ========= MODEL =========
def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, 3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )

class UNet(nn.Module):
    def __init__(self, in_ch=8, out_ch=1, base=32):
        super().__init__()
        self.enc1 = conv_block(in_ch, base)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = conv_block(base, base*2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = conv_block(base*2, base*4)
        self.pool3 = nn.MaxPool2d(2)
        self.mid  = conv_block(base*4, base*8)

        self.up3  = nn.ConvTranspose2d(base*8, base*4, 2, stride=2)
        self.dec3 = conv_block(base*8, base*4)
        self.up2  = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.dec2 = conv_block(base*4, base*2)
        self.up1  = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.dec1 = conv_block(base*2, base)
        self.out  = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        m  = self.mid(self.pool3(e3))
        d3 = self.up3(m); d3 = torch.cat([d3, e3], dim=1); d3 = self.dec3(d3)
        d2 = self.up2(d3); d2 = torch.cat([d2, e2], dim=1); d2 = self.dec2(d2)
        d1 = self.up1(d2); d1 = torch.cat([d1, e1], dim=1); d1 = self.dec1(d1)
        return self.out(d1)

def pad_to_multiple(x, mult=8):
    h, w = x.shape[1], x.shape[2]
    pad_h = (mult - (h % mult)) % mult
    pad_w = (mult - (w % mult)) % mult
    if pad_h or pad_w:
        x = np.pad(x, ((0,0),(0,pad_h),(0,pad_w)), mode="reflect")
    return x, pad_h, pad_w

def main():
    # Check files exist
    if not os.path.exists(STACK_TIF):
        raise FileNotFoundError(f"❌ Stack file not found: {STACK_TIF}")
    
    if not os.path.exists(MODEL_PTH):
        raise FileNotFoundError(f"❌ Model not found: {MODEL_PTH}")

    print("\n✅ Files found!")
    print(f"   Stack: {STACK_TIF}")
    print(f"   Model: {MODEL_PTH}\n")

    # Load model
    model = UNet(in_ch=8).to(DEVICE)
    sd = torch.load(MODEL_PTH, map_location=DEVICE)
    model.load_state_dict(sd)
    model.eval()
    print("✅ Model loaded\n")

    os.makedirs(os.path.dirname(OUT_PROB), exist_ok=True)

    with rasterio.open(STACK_TIF) as src:
        print(f"Image size: {src.width} x {src.height}")
        print(f"Bands: {src.count}")
        print(f"Processing in {TILE}x{TILE} tiles...\n")
        
        prof = src.profile.copy()

        prob_prof = prof.copy()
        prob_prof.update(count=1, dtype="float32", compress="DEFLATE", predictor=2,
                         tiled=True, blockxsize=512, blockysize=512, bigtiff="IF_SAFER")

        mask_prof = prof.copy()
        mask_prof.update(count=1, dtype="uint8", compress="DEFLATE",
                         tiled=True, blockxsize=512, blockysize=512, bigtiff="IF_SAFER")

        with rasterio.open(OUT_PROB, "w", **prob_prof) as dst_prob, \
             rasterio.open(OUT_MASK, "w", **mask_prof) as dst_mask:

            for row0 in tqdm(range(0, src.height, TILE), desc="Inference rows"):
                h = min(TILE, src.height - row0)
                for col0 in range(0, src.width, TILE):
                    w = min(TILE, src.width - col0)
                    window = Window(col0, row0, w, h)

                    x = src.read(window=window).astype(np.float32) / BAND_SCALE
                    x, pad_h, pad_w = pad_to_multiple(x, mult=8)

                    xt = torch.from_numpy(x[None, ...]).to(DEVICE)
                    with torch.no_grad():
                        prob = torch.sigmoid(model(xt)).cpu().numpy()[0,0]

                    prob = prob[:h, :w]
                    mask = (prob >= THRESH).astype(np.uint8)

                    dst_prob.write(prob.astype(np.float32), 1, window=window)
                    dst_mask.write(mask, 1, window=window)

    print("\n" + "="*70)
    print("✅ INFERENCE COMPLETE!")
    print("="*70)
    print(f"Probability map: {OUT_PROB}")
    print(f"Binary mask: {OUT_MASK}")
    print("="*70)
    print("\nNext step: Create visualizations with bounding boxes")

if __name__ == "__main__":
    main()