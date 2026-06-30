import os
import shutil
from pathlib import Path

def sample_keyframes(dataset_dir, output_dir, every_n=15):
    """
    Samples every Nth frame from each event subfolder.
    90 frames at every_n=15 → 6 frames per play
    """
    dataset_path = Path(dataset_dir)
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    for event_folder in dataset_path.iterdir():
        if not event_folder.is_dir():
            continue
            
        frames = sorted(event_folder.glob("*.jpg")) + \
                 sorted(event_folder.glob("*.png"))
        
        if not frames:
            continue

        # Sample every Nth frame
        sampled = frames[::every_n]
        
        # Output folder per event type
        out_event = output_path / event_folder.name
        out_event.mkdir(exist_ok=True)
        
        for frame in sampled:
            shutil.copy(frame, out_event / frame.name)
        
        print(f"{event_folder.name}: {len(frames)} frames → {len(sampled)} sampled")

# Run it
sample_keyframes(
    dataset_dir="/Users/ryan/Desktop/Streamlit Apps/3dNBASHotvisualizer/shottracking/dataset",
    output_dir="/Users/ryan/Desktop/Streamlit Apps/3dNBASHotvisualizer/shottracking/dataset_sampled",
    every_n=3  # adjust this — higher = fewer frames per play
)