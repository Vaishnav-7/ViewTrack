import numpy as np
import torch
import cv2

class FastReIDExtractor:
    """FastReID feature extractor for re-identification."""
    
    def __init__(self, model_path, device='cuda'):
        self.device = device
        
        try:
            # Try to import FastReID
            from fastreid.config import get_cfg
            from fastreid.modeling.meta_arch import build_model
            from fastreid.utils.checkpoint import Checkpointer
            
            cfg = get_cfg()
            cfg.merge_from_file(model_path)  # Config file path
            cfg.MODEL.DEVICE = device
            
            self.model = build_model(cfg)
            self.model.eval()
            
            Checkpointer(self.model).load(cfg.MODEL.WEIGHTS)
            
            self.cfg = cfg
            
        except ImportError:
            print("FastReID not installed. Using dummy feature extractor.")
            self.model = None
    
    def extract(self, img, detections):
        """Extract ReID features for detections.
        
        Args:
            img: Full image
            detections: List of Detection objects
        
        Returns:
            Updated detections with features
        """
        if self.model is None:
            # Use dummy features if FastReID not available
            for det in detections:
                det.feat = np.random.randn(512).astype(np.float32)
                det.feat /= np.linalg.norm(det.feat)
            return detections
        
        if len(detections) == 0:
            return detections
        
        # Crop patches
        patches = []
        for det in detections:
            x1, y1, x2, y2 = map(int, det.tlbr)
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(img.shape[1], x2)
            y2 = min(img.shape[0], y2)
            
            patch = img[y1:y2, x1:x2]
            if patch.size == 0:
                patches.append(np.zeros((128, 64, 3), dtype=np.uint8))
            else:
                # Resize to standard ReID size
                patch = cv2.resize(patch, (64, 128))
                patches.append(patch)
        
        # Batch inference
        patches = np.array(patches)
        patches = torch.from_numpy(patches).permute(0, 3, 1, 2).float()
        patches = patches.to(self.device)
        
        with torch.no_grad():
            features = self.model(patches)
            features = features.cpu().numpy()
        
        # Normalize features
        features = features / (np.linalg.norm(features, axis=1, keepdims=True) + 1e-12)
        
        # Assign to detections
        for i, det in enumerate(detections):
            det.feat = features[i]
            det.curr_feat = features[i]
        
        return detections