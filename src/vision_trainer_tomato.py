import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import os
import copy
from config import Config

class TomatoVisionTrainer:
    def __init__(self):
        self.device = Config.get_device()
        
        # --- OVERRIDE PATHS: Target ONLY the Tomato folder ---
        self.tomato_data_dir = os.path.join(Config.DATA_DIR, "raw_images_tomato")
        
        # Save model with a specific name so we don't overwrite others
        self.save_path = os.path.join(Config.MODEL_DIR, "forest_resnet50_tomato_v3.pth")
        
        print(f"🍅 TOMATO V3 TRAINER INITIALIZED")
        print(f"   Target Data: {self.tomato_data_dir}")
        print(f"   Target Model: {self.save_path}")
        
    def train(self):
        print(f"\n🎓 Starting Training on {self.device}...")
        
        if not os.path.exists(self.tomato_data_dir):
            print(f"❌ Error: Folder '{self.tomato_data_dir}' not found.")
            print("   Please run 'data_setup_tomato.py' first!")
            return

        # 1. Data Prep (With Augmentation)
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomRotation(30),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        dataset = datasets.ImageFolder(self.tomato_data_dir, transform=transform)
        print(f"   ✅ Loaded {len(dataset)} images from {len(dataset.classes)} classes.")
        
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_data, val_data = random_split(dataset, [train_size, val_size])
        
        # Fast batch size
        train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=32)
        
        # 2. Model Prep (ResNet50)
        print("   🧠 Building ResNet50...")
        model = models.resnet50(weights='DEFAULT')
        
        # Freeze base
        for param in model.parameters():
            param.requires_grad = False
        # Unfreeze head
        for param in model.layer4.parameters():
            param.requires_grad = True
            
        model.fc = nn.Linear(model.fc.in_features, len(dataset.classes))
        model = model.to(self.device)
        
        # 3. Training Loop
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=0.0001)
        
        best_acc = 0.0
        best_wts = copy.deepcopy(model.state_dict())
        
        # 10 Epochs is enough for just tomatoes
        epochs = 10
        
        for epoch in range(epochs):
            model.train()
            
            loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", unit="batch")
            
            for inputs, labels in loop:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                loop.set_postfix(loss=loss.item())
                
            # Validation
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for inputs, labels in val_loader:
                    inputs, labels = inputs.to(self.device), labels.to(self.device)
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    # FIX for MPS: ensure float calculation
                    correct += torch.sum(preds == labels.data).item()
                    total += labels.size(0)
            
            acc = correct / total
            print(f"   Epoch {epoch+1} - Val Accuracy: {acc:.4f}")
            
            if acc > best_acc:
                best_acc = acc
                best_wts = copy.deepcopy(model.state_dict())
        
        # 4. Save
        if not os.path.exists(Config.MODEL_DIR):
            os.makedirs(Config.MODEL_DIR)
        
        torch.save(best_wts, self.save_path)
        print(f"\n✅ Training Complete. Best Acc: {best_acc:.4f}")
        print(f"💾 Model Saved: {self.save_path}")

if __name__ == "__main__":
    trainer = TomatoVisionTrainer()
    trainer.train()