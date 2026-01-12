import cv2

class GMC:
    """Global Motion Compensation to handle camera movement."""
    
    def __init__(self, method='orb'):
        self.method = method
        self.detector = cv2.FastFeatureDetector_create(20)
        self.extractor = cv2.ORB_create()
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.prev_frame = None
        self.prev_keypoints = None
        self.prev_descriptors = None
        
    def apply(self, frame, detections=None):
        """Compute camera motion between frames.
        
        Args:
            frame: Current frame
            detections: Optional detections to mask out
        
        Returns:
            Homography matrix (3x3)
        """
        if self.prev_frame is None:
            self.prev_frame = frame.copy()
            self.prev_keypoints, self.prev_descriptors = self._detect(frame)
            return np.eye(3)
        
        keypoints, descriptors = self._detect(frame)
        
        if descriptors is None or self.prev_descriptors is None:
            self.prev_frame = frame.copy()
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return np.eye(3)
        
        # Match features
        matches = self.matcher.knnMatch(self.prev_descriptors, descriptors, k=2)
        
        # Apply ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)
        
        if len(good_matches) < 4:
            self.prev_frame = frame.copy()
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return np.eye(3)
        
        # Estimate homography
        prev_pts = np.float32([self.prev_keypoints[m.queryIdx].pt 
                               for m in good_matches]).reshape(-1, 1, 2)
        curr_pts = np.float32([keypoints[m.trainIdx].pt 
                               for m in good_matches]).reshape(-1, 1, 2)
        
        H, mask = cv2.findHomography(prev_pts, curr_pts, cv2.RANSAC, 5.0)
        
        if H is None:
            H = np.eye(3)
        
        self.prev_frame = frame.copy()
        self.prev_keypoints = keypoints
        self.prev_descriptors = descriptors
        
        return H
    
    def _detect(self, frame):
        """Detect and extract features."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        keypoints = self.detector.detect(gray)
        keypoints, descriptors = self.extractor.compute(gray, keypoints)
        return keypoints, descriptors