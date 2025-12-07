import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, models, transforms
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
import os
import copy
from config import Config

class VisionTrainer:
    def __init__(self):
        self.device = Config.get_device()
        
    def train(self):
        print(f"\n🎓 Starting Vision Training on {self.device}...")
        
        # 1. Data Prep
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomRotation(30),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        dataset = datasets.ImageFolder(Config.RAW_IMG_DIR, transform=transform)
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_data, val_data = random_split(dataset, [train_size, val_size])
        
        train_loader = DataLoader(train_data, batch_size=Config.BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=Config.BATCH_SIZE)
        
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
        optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE)
        
        best_acc = 0.0
        best_wts = copy.deepcopy(model.state_dict())
        
        for epoch in range(Config.EPOCHS):
            model.train()
            running_loss = 0.0
            
            # Progress bar for the Epoch
            loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{Config.EPOCHS}", leave=False)
            
            for inputs, labels in loop:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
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
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)
            
            acc = correct / total
            print(f"   Epoch {epoch+1} - Val Acc: {acc:.4f}")
            
            if acc > best_acc:
                best_acc = acc
                best_wts = copy.deepcopy(model.state_dict())
        
        # 4. Save
        if not os.path.exists(Config.MODEL_DIR):
            os.makedirs(Config.MODEL_DIR)
        
        torch.save(best_wts, Config.VISION_MODEL_PATH)
        print(f"✅ Training Complete. Best Acc: {best_acc:.4f}")
        print(f"💾 Model Saved: {Config.VISION_MODEL_PATH}")

if __name__ == "__main__":
    trainer = VisionTrainer()
    trainer.train()