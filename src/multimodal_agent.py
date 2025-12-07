import torch
import torch.nn as nn
from transformers import BlipProcessor, BlipForConditionalGeneration
from torchvision import models, transforms, datasets
from PIL import Image
import os
from config import Config

# --- CENTRALIZED TREATMENT DATABASE ---
TREATMENT_PLAN = {
    "Tomato___Bacterial_spot": 
        "ACTION: Apply copper-based bactericides immediately. Remove and destroy infected leaves to stop spread.",
    
    "Tomato___Early_blight": 
        "ACTION: Improve airflow, avoid overhead watering, and apply fungicides (chlorothalonil or copper).",
    
    "Tomato___Late_blight": 
        "CRITICAL: Highly contagious! Remove entire infected plants immediately. Apply protective fungicide to neighbors.",
    
    "Tomato___Leaf_Mold": 
        "ACTION: Reduce greenhouse humidity levels and increase ventilation. Fungicides may be needed.",
    
    "Tomato___Septoria_leaf_spot": 
        "ACTION: Remove lower infected leaves. Apply fungicide and ensure crop rotation next season.",
    
    "Tomato___Spider_mites Two-spotted_spider_mite": 
        "ACTION: Isolate plant. Spray with neem oil or insecticidal soap. Introduce predatory mites if possible.",
    
    "Tomato___Target_Spot": 
        "ACTION: Apply approved fungicides. Keep foliage dry and improve air circulation.",
    
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": 
        "ACTION: Control Whiteflies (the vector) using sticky traps or insecticides. Remove infected plants to prevent virus spread.",
    
    "Tomato___Tomato_mosaic_virus": 
        "NO CURE: Remove and burn infected plants. Wash hands and tools thoroughly (highly contagious via touch).",
    
    "Tomato___healthy": 
        "STATUS: Plant is healthy. Continue regular watering and monitoring."
}

class MultimodalSentinel:
    def __init__(self):
        self.device = Config.get_device()
        print(f"🤖 Booting Tomato Sentinel AI on {self.device}...")
        
        # 1. Load Vision Model
        self.vision_model = self._load_vision_model()
        
        # 2. Load Language Model
        print("   🧠 Loading Language Center (BLIP)...")
        try:
            self.processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
            self.lang_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(self.device)
        except Exception as e:
            print(f"   ⚠️ Warning: Language Model issue: {e}")
            self.lang_model = None
        
        # Load classes
        dummy = datasets.ImageFolder(Config.RAW_IMG_DIR)
        self.classes = dummy.classes

    def _load_vision_model(self):
        num_classes = len(datasets.ImageFolder(Config.RAW_IMG_DIR).classes)
        model = models.resnet50(weights=None)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, num_classes)
        
        if os.path.exists(Config.VISION_MODEL_PATH):
            try:
                state_dict = torch.load(Config.VISION_MODEL_PATH, map_location=self.device)
                model.load_state_dict(state_dict)
                model.to(self.device)
                model.eval()
                print(f"   ✅ Vision Module Loaded: {os.path.basename(Config.VISION_MODEL_PATH)}")
            except Exception as e:
                print(f"   ❌ Error loading weights: {e}")
        else:
            print(f"   ❌ Error: Model file not found at {Config.VISION_MODEL_PATH}")
        return model

    def analyze_sample(self, image_path):
        if not os.path.exists(image_path):
            return {"diagnosis": "Error", "confidence": 0, "recommendation": "File not found"}
            
        img = Image.open(image_path).convert('RGB')
        
        # A. Vision Prediction
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        inputs = transform(img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            output = self.vision_model(inputs)
            probs = torch.nn.functional.softmax(output, dim=1)
            conf, pred = torch.max(probs, 1)
            diagnosis = self.classes[pred.item()]
            confidence_score = conf.item() * 100
            
        # B. Language Description
        description = "N/A"
        if self.lang_model:
            inputs_lang = self.processor(img, text="a photo of a tomato leaf with", return_tensors="pt").to(self.device)
            out = self.lang_model.generate(**inputs_lang, max_new_tokens=30)
            description = self.processor.decode(out[0], skip_special_tokens=True)
        
        # C. Retrieve Recommendation
        # We perform the lookup right here inside the agent
        rec = TREATMENT_PLAN.get(diagnosis, "Consult an agriculturalist for specific advice.")

        return {
            "diagnosis": diagnosis,
            "confidence": confidence_score,
            "visual_description": description,
            "recommendation": rec  
        }