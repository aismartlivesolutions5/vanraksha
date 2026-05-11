import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ========= CONFIG =========
DATASET_DIR = r"C:\forest_dataset\dataset_npz_v2"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODEL_DIR, "unet_best_v2.pth")

# Training parameters
BATCH_SIZE = 4  # Small batch for CPU training
EPOCHS = 30
LEARNING_RATE = 0.001
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print("="*70)
print("FOREST ENCROACHMENT DETECTION - U-NET TRAINING")
print("="*70)
print(f"Device: {DEVICE}")
print(f"Dataset: {DATASET_DIR}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Epochs: {EPOCHS}")
print("="*70)

# ========= DATASET =========
class ForestDataset(Dataset):
    def __init__(self, npz_dir):
        self.files = glob.glob(os.path.join(npz_dir, "*.npz"))
        print(f"Found {len(self.files)} samples in {npz_dir}")
        
    def __len__(self):
        return len(self.files)
    
    def __getitem__(self, idx):
        data = np.load(self.files[idx])
        x = data['x'].astype(np.float32)  # (8, 256, 256)
        y = data['y'].astype(np.float32)  # (256, 256)
        
        # Add channel dimension to y
        y = y[np.newaxis, ...]  # (1, 256, 256)
        
        return torch.from_numpy(x), torch.from_numpy(y)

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
        # Encoder
        self.enc1 = conv_block(in_ch, base)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = conv_block(base, base*2)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = conv_block(base*2, base*4)
        self.pool3 = nn.MaxPool2d(2)
        
        # Bottleneck
        self.mid  = conv_block(base*4, base*8)
        
        # Decoder
        self.up3  = nn.ConvTranspose2d(base*8, base*4, 2, stride=2)
        self.dec3 = conv_block(base*8, base*4)
        self.up2  = nn.ConvTranspose2d(base*4, base*2, 2, stride=2)
        self.dec2 = conv_block(base*4, base*2)
        self.up1  = nn.ConvTranspose2d(base*2, base, 2, stride=2)
        self.dec1 = conv_block(base*2, base)
        
        # Output
        self.out  = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        
        # Bottleneck
        m = self.mid(self.pool3(e3))
        
        # Decoder with skip connections
        d3 = self.up3(m)
        d3 = torch.cat([d3, e3], dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        return self.out(d1)

# ========= LOSS & METRICS =========
class DiceBCELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
    
    def forward(self, pred, target):
        # BCE loss
        bce_loss = self.bce(pred, target)
        
        # Dice loss
        pred_sig = torch.sigmoid(pred)
        smooth = 1e-5
        intersection = (pred_sig * target).sum()
        dice_loss = 1 - (2. * intersection + smooth) / (pred_sig.sum() + target.sum() + smooth)
        
        return bce_loss + dice_loss

def calculate_iou(pred, target, threshold=0.5):
    pred = (torch.sigmoid(pred) > threshold).float()
    intersection = (pred * target).sum()
    union = pred.sum() + target.sum() - intersection
    iou = (intersection + 1e-5) / (union + 1e-5)
    return iou.item()

# ========= TRAINING =========
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0
    total_iou = 0
    
    pbar = tqdm(loader, desc="Training")
    for x, y in pbar:
        x, y = x.to(device), y.to(device)
        
        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        total_iou += calculate_iou(pred, y)
        
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return total_loss / len(loader), total_iou / len(loader)

def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    total_iou = 0
    
    with torch.no_grad():
        for x, y in tqdm(loader, desc="Validation"):
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = criterion(pred, y)
            
            total_loss += loss.item()
            total_iou += calculate_iou(pred, y)
    
    return total_loss / len(loader), total_iou / len(loader)

# ========= MAIN =========
def main():
    # Load datasets
    train_dataset = ForestDataset(os.path.join(DATASET_DIR, "train"))
    val_dataset = ForestDataset(os.path.join(DATASET_DIR, "val"))
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    # Initialize model
    model = UNet(in_ch=8, out_ch=1, base=32).to(DEVICE)
    criterion = DiceBCELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    print(f"\nModel parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print("\nStarting training...\n")
    
    best_val_iou = 0
    
    for epoch in range(EPOCHS):
        print(f"\n{'='*70}")
        print(f"Epoch {epoch+1}/{EPOCHS}")
        print('='*70)
        
        # Train
        train_loss, train_iou = train_epoch(model, train_loader, criterion, optimizer, DEVICE)
        
        # Validate
        val_loss, val_iou = validate(model, val_loader, criterion, DEVICE)
        
        print(f"\nResults:")
        print(f"  Train Loss: {train_loss:.4f} | Train IoU: {train_iou:.4f}")
        print(f"  Val Loss:   {val_loss:.4f} | Val IoU:   {val_iou:.4f}")
        
        # Save best model
        if val_iou > best_val_iou:
            best_val_iou = val_iou
            torch.save(model.state_dict(), MODEL_PATH)
            print(f"  ✅ New best model saved! (IoU: {val_iou:.4f})")
    
    print("\n" + "="*70)
    print("✅ TRAINING COMPLETE!")
    print("="*70)
    print(f"Best validation IoU: {best_val_iou:.4f}")
    print(f"Model saved to: {MODEL_PATH}")
    print("="*70)
    print("\nNext step: Run inference with 07_infer_full_AOI.py")

if __name__ == "__main__":
    main()