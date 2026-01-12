import numpy as np
from scipy.optimize import linear_sum_assignment

def iou_distance(atracks, btracks):
    """Compute IoU distance matrix between two lists of tracks.
    
    Args:
        atracks: List of tracks A
        btracks: List of tracks B
    
    Returns:
        Cost matrix (distance = 1 - IoU)
    """
    if len(atracks) == 0 or len(btracks) == 0:
        return np.zeros((len(atracks), len(btracks)))
    
    atlbrs = np.array([track.tlbr for track in atracks])
    btlbrs = np.array([track.tlbr for track in btracks])
    
    ious = bbox_ious(atlbrs, btlbrs)
    cost_matrix = 1 - ious
    
    return cost_matrix

def bbox_ious(boxes_a, boxes_b):
    """Compute IoU between two sets of boxes.
    
    Args:
        boxes_a: Nx4 array [x1, y1, x2, y2]
        boxes_b: Mx4 array [x1, y1, x2, y2]
    
    Returns:
        NxM IoU matrix
    """
    area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
    area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])
    
    iw = np.minimum(boxes_a[:, 2:3], boxes_b[:, 2].T) - \
         np.maximum(boxes_a[:, 0:1], boxes_b[:, 0].T)
    ih = np.minimum(boxes_a[:, 3:4], boxes_b[:, 3].T) - \
         np.maximum(boxes_a[:, 1:2], boxes_b[:, 1].T)
    
    iw = np.maximum(iw, 0)
    ih = np.maximum(ih, 0)
    
    intersection = iw * ih
    union = area_a[:, None] + area_b - intersection
    
    ious = intersection / np.maximum(union, 1e-6)
    return ious

def embedding_distance(tracks, detections, metric='cosine'):
    """Compute appearance distance using ReID features.
    
    Args:
        tracks: List of Track objects with smooth_feat
        detections: List of Detection objects with curr_feat
        metric: Distance metric (cosine or euclidean)
    
    Returns:
        Cost matrix
    """
    cost_matrix = np.zeros((len(tracks), len(detections)), dtype=np.float32)
    
    if cost_matrix.size == 0:
        return cost_matrix
    
    track_features = np.array([track.smooth_feat for track in tracks])
    det_features = np.array([det.curr_feat for det in detections])
    
    if metric == 'cosine':
        # Cosine distance = 1 - cosine similarity
        cost_matrix = 1 - np.dot(track_features, det_features.T)
    else:
        # Euclidean distance
        cost_matrix = np.linalg.norm(
            track_features[:, None] - det_features[None, :], axis=2)
    
    return cost_matrix

def fuse_score(cost_matrix, detections):
    """Fuse cost matrix with detection scores."""
    if cost_matrix.size == 0:
        return cost_matrix
    
    iou_sim = 1 - cost_matrix
    det_scores = np.array([det.score for det in detections])
    fuse_sim = iou_sim * det_scores[None, :]
    fuse_cost = 1 - fuse_sim
    
    return fuse_cost

def linear_assignment(cost_matrix, thresh):
    """Solve linear assignment problem.
    
    Args:
        cost_matrix: NxM cost matrix
        thresh: Cost threshold for valid matches
    
    Returns:
        matches: List of (track_idx, det_idx) tuples
        unmatched_a: Unmatched track indices
        unmatched_b: Unmatched detection indices
    """
    if cost_matrix.size == 0:
        return [], list(range(cost_matrix.shape[0])), list(range(cost_matrix.shape[1]))
    
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    
    matches = []
    unmatched_a = []
    unmatched_b = list(range(cost_matrix.shape[1]))
    
    for r, c in zip(row_ind, col_ind):
        if cost_matrix[r, c] <= thresh:
            matches.append((r, c))
            if c in unmatched_b:
                unmatched_b.remove(c)
        else:
            unmatched_a.append(r)
    
    for r in range(cost_matrix.shape[0]):
        if r not in row_ind:
            unmatched_a.append(r)
    
    return matches, unmatched_a, unmatched_b