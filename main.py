import cv2
import argparse
from pathlib import Path

def run_tracking(args):
    """Run ViewTrack on video or image sequence."""
    
    # Initialize detector
    print("Loading detector...")
    if args.detector == 'yolox':
        detector = YOLOXDetector(
            model_path=args.detector_weights,
            device=args.device,
            conf_thresh=args.conf_thresh
        )
    else:
        detector = YOLOv7Detector(
            weights_path=args.detector_weights,
            device=args.device,
            conf_thresh=args.conf_thresh
        )
    
    # Initialize ReID extractor
    print("Loading ReID model...")
    reid_extractor = FastReIDExtractor(
        model_path=args.reid_config,
        device=args.device
    )
    
    # Initialize tracker
    print("Initializing tracker...")
    tracker = ViewTracker(
        track_thresh=args.track_thresh,
        track_buffer=args.track_buffer,
        match_thresh=args.match_thresh
    )
    
    # Open video
    cap = cv2.VideoCapture(args.input_video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Setup output video
    if args.output_video:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(args.output_video, fourcc, fps, (width, height))
    else:
        out = None
    
    frame_id = 0
    results = []
    
    print("Processing video...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_id += 1
        
        # 1. Run detection
        detections = detector.detect(frame)
        
        # 2. Extract ReID features
        detections = reid_extractor.extract(frame, detections)
        
        # 3. Update tracker
        online_targets = tracker.update(detections, frame)
        
        # 4. Visualize results
        online_tlwhs = [t.tlwh for t in online_targets]
        online_ids = [t.track_id for t in online_targets]
        online_scores = [t.score for t in online_targets]
        
        # Draw bounding boxes
        vis_frame = visualize_tracks(
            frame, online_tlwhs, online_ids, online_scores, 
            fps=fps, frame_id=frame_id
        )
        
        # Save results
        for tlwh, track_id, score in zip(online_tlwhs, online_ids, online_scores):
            results.append([frame_id, track_id, *tlwh, score, -1, -1, -1])
        
        # Write output
        if out is not None:
            out.write(vis_frame)
        
        # Display
        if args.display:
            cv2.imshow('ViewTrack', vis_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        if frame_id % 100 == 0:
            print(f"Processed {frame_id} frames, {len(online_targets)} tracks")
    
    # Save tracking results to file
    if args.output_results:
        save_results(results, args.output_results)
    
    cap.release()
    if out is not None:
        out.release()
    cv2.destroyAllWindows()
    
    print(f"Tracking complete! Processed {frame_id} frames.")


def visualize_tracks(img, tlwhs, track_ids, scores, fps=30, frame_id=0):
    """Visualize tracking results on image."""
    img = img.copy()
    
    # Draw FPS and frame info
    text = f'Frame: {frame_id} | FPS: {fps:.1f} | Tracks: {len(tlwhs)}'
    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                0.8, (0, 255, 0), 2)
    
    # Draw tracks
    for tlwh, track_id, score in zip(tlwhs, track_ids, scores):
        x1, y1, w, h = tlwh
        x1, y1, w, h = int(x1), int(y1), int(w), int(h)
        
        # Generate color from track_id
        color = get_color(track_id)
        
        # Draw bounding box
        cv2.rectangle(img, (x1, y1), (x1 + w, y1 + h), color, 2)
        
        # Draw track ID and score
        label = f'ID:{track_id} {score:.2f}'
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                   0.6, color, 2)
    
    return img


def get_color(idx):
    """Generate consistent color for track ID."""
    idx = idx * 3
    color = ((37 * idx) % 255, (17 * idx) % 255, (29 * idx) % 255)
    return color


def save_results(results, output_path):
    """Save tracking results in MOT format."""
    with open(output_path, 'w') as f:
        for row in results:
            print(','.join(map(str, row)), file=f)
    print(f"Results saved to {output_path}")