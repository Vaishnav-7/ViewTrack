import numpy as np
from enum import Enum
from tracker.kalman_filter import KalmanFilter

class ViewType(Enum):
    """Camera viewpoint types."""
    FRONT = 1  # Front or side view
    TOP = 2    # Top-down or bird's eye view

class STrack:
    """Single target track with Kalman filter and ReID features."""
    
    shared_kalman = KalmanFilter()
    track_id_count = 0
    
    def __init__(self, tlwh, score, feat=None):
        # Bounding box in tlwh format
        self._tlwh = np.asarray(tlwh, dtype=np.float32)
        self.kalman_filter = None
        self.mean, self.covariance = None, None
        self.is_activated = False
        
        self.score = score
        self.tracklet_len = 0
        
        # ReID features
        self.curr_feat = feat
        self.smooth_feat = None
        self.alpha = 0.9  # EMA smoothing factor
        if feat is not None:
            self.update_features(feat)
        
        self.track_id = 0
        self.state = 'new'
        self.frame_id = 0
        self.start_frame = 0
        
    def update_features(self, feat):
        """Update appearance features with exponential moving average."""
        feat = feat / np.linalg.norm(feat)
        self.curr_feat = feat
        if self.smooth_feat is None:
            self.smooth_feat = feat
        else:
            self.smooth_feat = self.alpha * self.smooth_feat + (1 - self.alpha) * feat
        self.smooth_feat = self.smooth_feat / np.linalg.norm(self.smooth_feat)
    
    def activate(self, kalman_filter, frame_id):
        """Start a new tracklet."""
        self.kalman_filter = kalman_filter
        self.track_id = self.next_id()
        
        self.mean, self.covariance = self.kalman_filter.initiate(
            self.tlwh_to_xyah(self._tlwh))
        
        self.tracklet_len = 0
        self.state = 'tracked'
        self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id
    
    def re_activate(self, new_track, frame_id, new_id=False):
        """Reactivate a lost track."""
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh))
        
        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)
        
        self.tracklet_len = 0
        self.state = 'tracked'
        self.is_activated = True
        self.frame_id = frame_id
        if new_id:
            self.track_id = self.next_id()
        self.score = new_track.score
    
    def predict(self):
        """Predict next state using Kalman filter."""
        mean_state = self.mean.copy()
        if self.state != 'tracked':
            mean_state[7] = 0
        self.mean, self.covariance = self.kalman_filter.predict(
            mean_state, self.covariance)
    
    def update(self, new_track, frame_id):
        """Update track with new detection."""
        self.frame_id = frame_id
        self.tracklet_len += 1
        
        new_tlwh = new_track.tlwh
        self.mean, self.covariance = self.kalman_filter.update(
            self.mean, self.covariance, self.tlwh_to_xyah(new_tlwh))
        
        if new_track.curr_feat is not None:
            self.update_features(new_track.curr_feat)
        
        self.state = 'tracked'
        self.is_activated = True
        self.score = new_track.score
    
    @property
    def tlwh(self):
        """Get current position in tlwh format."""
        if self.mean is None:
            return self._tlwh.copy()
        ret = self.mean[:4].copy()
        ret[2] *= ret[3]
        ret[:2] -= ret[2:] / 2
        return ret
    
    @property
    def tlbr(self):
        """Get current position in tlbr format."""
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret
    
    @staticmethod
    def tlwh_to_xyah(tlwh):
        """Convert tlwh to xyah (center x, center y, aspect ratio, height)."""
        ret = np.asarray(tlwh).copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret
    
    @staticmethod
    def next_id():
        STrack.track_id_count += 1
        return STrack.track_id_count
    
    def mark_lost(self):
        self.state = 'lost'
    
    def mark_removed(self):
        self.state = 'removed'


class ViewTracker:
    """View-Adaptive Multi-Object Tracker with Depth Cues."""
    
    def __init__(self, track_thresh=0.5, track_buffer=30, match_thresh=0.8):
        self.tracked_stracks = []  # Active tracks
        self.lost_stracks = []     # Lost tracks
        self.removed_stracks = []  # Removed tracks
        
        self.frame_id = 0
        self.track_thresh = track_thresh
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        
        self.kalman_filter = KalmanFilter()
        self.gmc = GMC()
        
        # View estimation
        self.view_type = ViewType.FRONT
        self.view_history = []
        
    def update(self, detections, img):
        """Update tracks with new detections.
        
        Args:
            detections: List of Detection objects with bbox, score, feat
            img: Current frame for GMC
        
        Returns:
            List of active tracks
        """
        self.frame_id += 1
        activated_stracks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []
        
        # Step 1: Estimate view type
        self.estimate_view(detections, img.shape[:2])
        
        # Step 2: Filter detections by score
        detections_high = [d for d in detections if d.score >= self.track_thresh]
        detections_low = [d for d in detections if d.score < self.track_thresh]
        
        # Step 3: Create STrack objects
        detections_high = [STrack(d.tlwh, d.score, d.feat) for d in detections_high]
        detections_low = [STrack(d.tlwh, d.score, d.feat) for d in detections_low]
        
        # Step 4: Add newly detected tracklets
        unconfirmed = [t for t in self.tracked_stracks if not t.is_activated]
        tracked_stracks = [t for t in self.tracked_stracks if t.is_activated]
        
        # Step 5: Predict current location with KF
        for track in tracked_stracks:
            track.predict()
        for track in unconfirmed:
            track.predict()
        
        # Step 6: Apply camera motion compensation
        H = self.gmc.apply(img, detections)
        for track in tracked_stracks + unconfirmed:
            self.apply_camera_motion(track, H)
        
        # Step 7: First association with high score detections
        dists = self.get_distance_matrix(tracked_stracks, detections_high)
        matches, u_track, u_detection = linear_assignment(dists, self.match_thresh)
        
        for itracked, idet in matches:
            track = tracked_stracks[itracked]
            det = detections_high[idet]
            if track.state == 'tracked':
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)
        
        # Step 8: Second association with low score detections
        detections_second = detections_low
        r_tracked_stracks = [tracked_stracks[i] for i in u_track 
                            if tracked_stracks[i].state == 'tracked']
        
        dists = iou_distance(r_tracked_stracks, detections_second)
        matches, u_track, u_detection_second = linear_assignment(dists, 0.5)
        
        for itracked, idet in matches:
            track = r_tracked_stracks[itracked]
            det = detections_second[idet]
            if track.state == 'tracked':
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:
                track.re_activate(det, self.frame_id, new_id=False)
                refind_stracks.append(track)
        
        # Step 9: Mark lost tracks
        for it in u_track:
            track = r_tracked_stracks[it]
            if track.state != 'lost':
                track.mark_lost()
                lost_stracks.append(track)
        
        # Step 10: Deal with unconfirmed tracks
        detections_high = [detections_high[i] for i in u_detection]
        dists = iou_distance(unconfirmed, detections_high)
        matches, u_unconfirmed, u_detection = linear_assignment(dists, 0.7)
        
        for itracked, idet in matches:
            unconfirmed[itracked].update(detections_high[idet], self.frame_id)
            activated_stracks.append(unconfirmed[itracked])
        
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)
        
        # Step 11: Initialize new tracks
        for inew in u_detection:
            track = detections_high[inew]
            if track.score < self.track_thresh:
                continue
            track.activate(self.kalman_filter, self.frame_id)
            activated_stracks.append(track)
        
        # Step 12: Update lost tracks
        for track in self.lost_stracks:
            if self.frame_id - track.frame_id > self.track_buffer:
                track.mark_removed()
                removed_stracks.append(track)
        
        # Update track lists
        self.tracked_stracks = [t for t in self.tracked_stracks 
                               if t.state == 'tracked']
        self.tracked_stracks = activated_stracks + refind_stracks
        self.lost_stracks = [t for t in self.lost_stracks 
                            if t.state == 'lost']
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = [t for t in self.lost_stracks 
                            if self.frame_id - t.frame_id <= self.track_buffer]
        self.removed_stracks.extend(removed_stracks)
        
        return [track for track in self.tracked_stracks if track.is_activated]
    
    def estimate_view(self, detections, img_shape):
        """Estimate camera viewpoint (Front vs Top).
        
        Strategy:
        - Front view: Objects lower in image are closer (larger boxes)
        - Top view: Box size less correlated with y-position
        """
        if len(detections) < 5:
            return
        
        heights = []
        y_centers = []
        
        for det in detections:
            x, y, w, h = det.tlwh
            heights.append(h)
            y_centers.append(y + h / 2)
        
        heights = np.array(heights)
        y_centers = np.array(y_centers) / img_shape[0]  # Normalize
        
        # Compute correlation between y-position and box height
        if len(heights) > 1:
            correlation = np.corrcoef(y_centers, heights)[0, 1]
            
            # Front view: positive correlation (lower = bigger)
            # Top view: weak or no correlation
            if abs(correlation) > 0.3:
                view_estimate = ViewType.FRONT
            else:
                view_estimate = ViewType.TOP
            
            self.view_history.append(view_estimate)
            
            # Smooth view estimation over last 10 frames
            if len(self.view_history) > 10:
                self.view_history.pop(0)
            
            front_votes = sum(1 for v in self.view_history if v == ViewType.FRONT)
            if front_votes > len(self.view_history) / 2:
                self.view_type = ViewType.FRONT
            else:
                self.view_type = ViewType.TOP
    
    def get_distance_matrix(self, tracks, detections):
        """Compute distance matrix with view-adaptive partition matching.
        
        This is the core VAPM (View Adaptive Partition Matching) strategy.
        """
        if len(tracks) == 0 or len(detections) == 0:
            return np.zeros((len(tracks), len(detections)))
        
        # Compute appearance distance
        appearance_dist = embedding_distance(tracks, detections)
        
        # Compute IoU distance
        iou_dist = iou_distance(tracks, detections)
        
        # Apply depth-based partitioning
        depth_mask = self.compute_depth_mask(tracks, detections)
        
        # Fuse distances
        fused_dist = 0.5 * appearance_dist + 0.5 * iou_dist
        
        # Apply depth mask (set impossible matches to high cost)
        fused_dist[depth_mask] = 1.5
        
        return fused_dist
    
    def compute_depth_mask(self, tracks, detections):
        """Compute depth relation mask based on pseudo-depth cues.
        
        Returns:
            Binary mask where True = depth order violation (should not match)
        """
        mask = np.zeros((len(tracks), len(detections)), dtype=bool)
        
        if self.view_type == ViewType.TOP:
            # Top view: depth less important
            return mask
        
        # Front view: use y-position and size as depth cues
        for i, track in enumerate(tracks):
            track_y = track.tlbr[3]  # Bottom of box
            track_h = track.tlbr[3] - track.tlbr[1]
            
            for j, det in enumerate(detections):
                det_y = det.tlbr[3]
                det_h = det.tlbr[3] - det.tlbr[1]
                
                # If detection is significantly lower but much smaller,
                # it's likely a depth order violation
                y_diff = det_y - track_y
                h_ratio = det_h / (track_h + 1e-6)
                
                if y_diff > 50 and h_ratio < 0.5:
                    mask[i, j] = True
                elif y_diff < -50 and h_ratio > 2.0:
                    mask[i, j] = True
        
        return mask
    
    def apply_camera_motion(self, track, H):
        """Apply camera motion compensation to track."""
        if H is None or np.allclose(H, np.eye(3)):
            return
        
        # Transform track position using homography
        x1, y1, x2, y2 = track.tlbr
        corners = np.array([[x1, y1], [x2, y2]], dtype=np.float32)
        corners = corners.reshape(-1, 1, 2)
        
        transformed = cv2.perspectiveTransform(corners, H)
        transformed = transformed.reshape(-1, 2)
        
        x1, y1 = transformed[0]
        x2, y2 = transformed[1]
        
        w = x2 - x1
        h = y2 - y1
        
        track._tlwh = np.array([x1, y1, w, h])

