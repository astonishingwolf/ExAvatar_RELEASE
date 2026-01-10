#!/usr/bin/env python3
"""
Normalize SAM 3D checkpoint files to ensure consistent format.
Converts both sam3d.pth and mhr_results.pth files to a standardized format:
- All parameters stored as numpy arrays (not lists)
- Consistent key naming
- Saved as mhr_results.pth in sam3d/ subdirectory
"""

import os
import os.path as osp
import torch
import numpy as np
import argparse
from glob import glob

def to_numpy(val):
    """Convert value to numpy array."""
    if isinstance(val, torch.Tensor):
        return val.cpu().numpy().astype(np.float32)
    elif isinstance(val, np.ndarray):
        return val.astype(np.float32)
    elif isinstance(val, (list, tuple)):
        return np.array(val, dtype=np.float32)
    else:
        # Try to convert scalar to array
        return np.array([val], dtype=np.float32).squeeze()

def normalize_sam3d_checkpoint(input_path, output_path):
    """
    Normalize a SAM 3D checkpoint file.
    
    Args:
        input_path: Path to input checkpoint (sam3d.pth or mhr_results.pth)
        output_path: Path to output normalized checkpoint (mhr_results.pth)
    """
    print(f"Loading checkpoint from: {input_path}")
    data = torch.load(input_path, map_location='cpu', weights_only=False)
    
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict, got {type(data)}")
    
    if 'results' not in data:
        raise ValueError("Checkpoint must contain 'results' key")
    
    print(f"Processing {len(data['results'])} frames...")
    
    # Normalize results - maintain filename key structure for compatibility
    normalized_results = {}
    processed_count = 0
    
    for image_filename, image_result in data['results'].items():
        if image_filename in ['metadata', 'failed_images']:
            continue
        
        # Preserve filename key structure
        # Get nested results (list of detected people)
        nested_results = image_result.get('results', [])
        if not nested_results or len(nested_results) == 0:
            print(f"  Warning: No results for {image_filename}")
            continue
        
        # Use the first person's result (assuming single person per image)
        person_result = nested_results[0]
        
        # Create normalized result maintaining original structure
        normalized_image_result = {
            'image_path': image_result.get('image_path', ''),
            'num_people': image_result.get('num_people', len(nested_results)),
            'results': []
        }
        
        # Normalize the first person's result - convert lists to numpy arrays
        normalized_person_result = {}
        
        # Handle each parameter type - normalize to numpy arrays
        param_keys = ['pred_vertices', 'pred_keypoints_3d', 'pred_joint_coords', 'pred_pose_raw', 
                     'pred_cam_t', 'global_rot', 'body_pose_params', 'hand_pose_params', 
                     'scale_params', 'shape_params', 'expr_params']
        
        for key in param_keys:
            if key in person_result:
                val = person_result[key]
                normalized_person_result[key] = to_numpy(val)
        
        # Keep other fields and normalize if needed
        for key in ['bbox', 'focal_length', 'mask', 'pred_keypoints_2d', 
                   'pred_global_rots', 'lhand_bbox', 'rhand_bbox']:
            if key in person_result:
                val = person_result[key]
                if isinstance(val, (list, tuple, torch.Tensor, np.ndarray)):
                    normalized_person_result[key] = to_numpy(val)
                else:
                    normalized_person_result[key] = val  # Keep scalars/None as-is
        
        # Add normalized person result to list
        normalized_image_result['results'] = [normalized_person_result]
        
        if normalized_person_result:
            normalized_results[image_filename] = normalized_image_result
            processed_count += 1
        
        if processed_count % 50 == 0:
            print(f"  Processed {processed_count} frames...")
    
    print(f"✓ Normalized {processed_count} frames")
    
    # Create normalized checkpoint structure
    normalized_data = {
        'metadata': data.get('metadata', {}),
        'results': normalized_results,
        'failed_images': data.get('failed_images', [])
    }
    
    # Ensure output directory exists
    output_dir = osp.dirname(output_path)
    os.makedirs(output_dir, exist_ok=True)
    
    # Save normalized checkpoint
    print(f"Saving normalized checkpoint to: {output_path}")
    torch.save(normalized_data, output_path)
    print(f"✓ Saved {len(normalized_results)} normalized frames")
    
    # Print summary
    print("\n" + "="*80)
    print("NORMALIZATION SUMMARY")
    print("="*80)
    print(f"Input file: {input_path}")
    print(f"Output file: {output_path}")
    print(f"Total frames: {len(normalized_results)}")
    
    if len(normalized_results) > 0:
        first_filename = sorted(normalized_results.keys())[0]
        first_image_result = normalized_results[first_filename]
        first_person = first_image_result['results'][0] if first_image_result.get('results') else {}
        print(f"\nSample frame ({first_filename}) parameters:")
        for key, val in list(first_person.items())[:10]:  # Show first 10 params
            if isinstance(val, np.ndarray):
                print(f"  {key}: shape={val.shape}, dtype={val.dtype}")
            else:
                print(f"  {key}: {type(val)}")
    
    return normalized_data

def process_subject_directory(subject_dir, force_overwrite=False):
    """
    Process a subject directory to normalize SAM 3D checkpoints.
    
    Args:
        subject_dir: Path to subject directory (e.g., /path/to/jogging)
        force_overwrite: If True, overwrite existing mhr_results.pth
    """
    subject_dir = osp.abspath(subject_dir)
    subject_name = osp.basename(subject_dir)
    
    print(f"\n{'='*80}")
    print(f"Processing subject: {subject_name}")
    print(f"Directory: {subject_dir}")
    print(f"{'='*80}")
    
    # Check for existing checkpoints
    sam3d_pth = osp.join(subject_dir, 'sam3d.pth')
    mhr_results_in_root = osp.join(subject_dir, 'mhr_results.pth')
    sam3d_dir = osp.join(subject_dir, 'sam3d')
    mhr_results_in_sam3d = osp.join(sam3d_dir, 'mhr_results.pth')
    sam3d_pth_in_sam3d = osp.join(sam3d_dir, 'sam3d.pth')
    
    # Determine input file
    input_file = None
    if osp.exists(sam3d_pth):
        input_file = sam3d_pth
        print(f"Found: {sam3d_pth}")
    elif osp.exists(mhr_results_in_root):
        input_file = mhr_results_in_root
        print(f"Found: {mhr_results_in_root}")
    elif osp.exists(sam3d_pth_in_sam3d):
        input_file = sam3d_pth_in_sam3d
        print(f"Found: {sam3d_pth_in_sam3d}")
    elif osp.exists(mhr_results_in_sam3d):
        input_file = mhr_results_in_sam3d
        print(f"Found: {mhr_results_in_sam3d}")
    else:
        print(f"✗ No SAM 3D checkpoint found in {subject_dir}")
        return False
    
    # Output file (always sam3d/mhr_results.pth)
    output_file = mhr_results_in_sam3d
    os.makedirs(sam3d_dir, exist_ok=True)
    
    # Check if output already exists
    if osp.exists(output_file) and not force_overwrite:
        print(f"⚠ Output file already exists: {output_file}")
        print("  Use --force to overwrite, or delete the file first")
        return False
    
    # Normalize and save
    try:
        normalize_sam3d_checkpoint(input_file, output_file)
        
        # Optionally remove old files if they're different
        if input_file != output_file:
            print(f"\nNote: Original file still exists at: {input_file}")
            print(f"      Normalized file saved at: {output_file}")
            print("      You may delete the original file if desired")
        
        return True
    except Exception as e:
        print(f"✗ Error processing {subject_dir}: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    parser = argparse.ArgumentParser(description='Normalize SAM 3D checkpoint files')
    parser.add_argument('--subject_dir', type=str, help='Path to subject directory (e.g., /path/to/jogging)')
    parser.add_argument('--base_dir', type=str, default='/data1/datasets/NeuMan/preprocessed/NeuMan',
                       help='Base directory containing multiple subjects')
    parser.add_argument('--subject_id', type=str, help='Subject ID to process (if using base_dir)')
    parser.add_argument('--all', action='store_true', help='Process all subjects in base_dir')
    parser.add_argument('--force', action='store_true', help='Overwrite existing mhr_results.pth files')
    
    args = parser.parse_args()
    
    if args.subject_dir:
        # Process single subject directory
        process_subject_directory(args.subject_dir, force_overwrite=args.force)
    elif args.subject_id:
        # Process subject from base directory
        subject_dir = osp.join(args.base_dir, args.subject_id)
        if not osp.exists(subject_dir):
            print(f"✗ Subject directory not found: {subject_dir}")
            return
        process_subject_directory(subject_dir, force_overwrite=args.force)
    elif args.all:
        # Process all subjects in base directory
        if not osp.exists(args.base_dir):
            print(f"✗ Base directory not found: {args.base_dir}")
            return
        
        subject_dirs = [d for d in glob(osp.join(args.base_dir, '*')) if osp.isdir(d)]
        print(f"Found {len(subject_dirs)} subject directories")
        
        success_count = 0
        for subject_dir in sorted(subject_dirs):
            if process_subject_directory(subject_dir, force_overwrite=args.force):
                success_count += 1
        
        print(f"\n{'='*80}")
        print(f"Completed: {success_count}/{len(subject_dirs)} subjects processed successfully")
        print(f"{'='*80}")
    else:
        parser.print_help()

if __name__ == '__main__':
    main()

