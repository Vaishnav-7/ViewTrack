import numpy as np
import torch
import torchvision
import cv2

class YOLOXDetector:
    """YOLOX object detector wrapper."""
    
    def __init__(self, model_path, device='cuda', conf_thresh=0.01, nms_thresh=0.65):
        self.device = device
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        
        # Load YOLOX model
        # Note: This assumes you have YOLOX installed
        # pip install yolox
        try:
            from yolox.exp import get_exp
            from yolox.utils import postprocess
            
            self.exp = get_exp(None, "yolox-x")  # or yolox-s, yolox-m
            self.model = self.exp.get_model()
            
            checkpoint = torch.load(model_path, map_location="cpu")
            self.model.load_state_dict(checkpoint["model"])
            self.model.to(device)
            self.model.eval()
            
            self.postprocess = postprocess
            
        except ImportError:
            print("YOLOX not installed. Install with: pip install yolox")
            raise
    
    def detect(self, img):
        """Run detection on image.
        
        Args:
            img: RGB image (HxWx3)
        
        Returns:
            List of Detection objects
        """
        img_info = {"height": img.shape[0], "width": img.shape[1]}
        
        # Preprocess
        img_tensor, ratio = self.preprocess(img)
        img_tensor = img_tensor.to(self.device)
        
        # Inference
        with torch.no_grad():
            outputs = self.model(img_tensor)
            outputs = self.postprocess(
                outputs, self.exp.num_classes, self.conf_thresh, self.nms_thresh
            )[0]
        
        if outputs is None:
            return []
        
        # Convert to Detection objects
        detections = []
        outputs = outputs.cpu().numpy()
        
        for output in outputs:
            x1, y1, x2, y2, score, cls_id = output[:6]
            
            # Scale back to original image
            x1 /= ratio
            y1 /= ratio
            x2 /= ratio
            y2 /= ratio
            
            # Filter for person class (0) if needed
            if cls_id != 0:  # 0 = person in COCO
                continue
            
            w = x2 - x1
            h = y2 - y1
            tlwh = [x1, y1, w, h]
            
            detections.append(Detection(tlwh, score, class_id=int(cls_id)))
        
        return detections
    
    def preprocess(self, img, input_size=(800, 1440)):
        """Preprocess image for YOLOX."""
        if len(img.shape) == 3:
            padded_img = np.ones((input_size[0], input_size[1], 3), dtype=np.uint8) * 114
        else:
            padded_img = np.ones(input_size, dtype=np.uint8) * 114
        
        r = min(input_size[0] / img.shape[0], input_size[1] / img.shape[1])
        resized_img = cv2.resize(
            img,
            (int(img.shape[1] * r), int(img.shape[0] * r)),
            interpolation=cv2.INTER_LINEAR,
        ).astype(np.uint8)
        
        padded_img[: int(img.shape[0] * r), : int(img.shape[1] * r)] = resized_img
        
        padded_img = padded_img.transpose((2, 0, 1))
        padded_img = np.ascontiguousarray(padded_img, dtype=np.float32)
        padded_img = torch.from_numpy(padded_img).unsqueeze(0)
        
        return padded_img, r