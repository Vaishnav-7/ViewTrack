import torch

class YOLOv7Detector:
    """YOLOv7 object detector wrapper."""
    
    def __init__(self, weights_path, device='cuda', conf_thresh=0.25, iou_thresh=0.45):
        self.device = device
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        
        # Load YOLOv7 model
        try:
            # Using torch.hub or direct model loading
            self.model = torch.hub.load('WongKinYiu/yolov7', 'custom', 
                                       weights_path, trust_repo=True)
            self.model.to(device)
            self.model.eval()
            
        except Exception as e:
            print(f"Error loading YOLOv7: {e}")
            print("Make sure yolov7 repository is available")
            raise
    
    def detect(self, img):
        """Run detection on image.
        
        Args:
            img: RGB image (HxWx3)
        
        Returns:
            List of Detection objects
        """
        # Run inference
        results = self.model(img)
        
        # Parse results
        detections = []
        pred = results.pred[0].cpu().numpy()  # x1, y1, x2, y2, conf, cls
        
        for *xyxy, conf, cls in pred:
            if cls != 0:  # Filter for person class
                continue
            
            if conf < self.conf_thresh:
                continue
            
            x1, y1, x2, y2 = xyxy
            w = x2 - x1
            h = y2 - y1
            tlwh = [x1, y1, w, h]
            
            detections.append(Detection(tlwh, float(conf), class_id=int(cls)))
        
        return detections