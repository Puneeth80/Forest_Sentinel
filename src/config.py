import os
import torch

class Config:
    # 1. Base Paths
    # We use this trick to find the root folder dynamically
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    DATA_DIR = os.path.join(PROJECT_ROOT, "data")
    
    # Target the Tomato Data
    RAW_IMG_DIR = os.path.join(DATA_DIR, "raw_images_tomato")
    
    SAT_DIR = os.path.join(DATA_DIR, "satellite_maps")
    MODEL_DIR = os.path.join(PROJECT_ROOT, "models", "checkpoints")
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")

    # 2. Vision Model Settings (UPDATED TO V3)
    # This MUST match the filename in your training logs
    VISION_MODEL_NAME = "forest_resnet50_tomato_v3.pth" 
    VISION_MODEL_PATH = os.path.join(MODEL_DIR, VISION_MODEL_NAME)
    
    BATCH_SIZE = 32
    EPOCHS = 10
    LEARNING_RATE = 0.0001
    
    # 3. Satellite Settings
    SATELLITE_AREA_SIZE = (512, 512)
    
    # 4. Hardware
    @staticmethod
    def get_device():
        if torch.backends.mps.is_available():
            return torch.device("mps") # Mac
        elif torch.cuda.is_available():
            return torch.device("cuda") # Nvidia
        else:
            return torch.device("cpu")