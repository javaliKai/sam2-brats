# IMPORTS
import os
import subprocess
import shutil
import zipfile
import torch
import cv2
import csv
import random
import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
import matplotlib.colors as mcolors
from skimage import measure
from torch.nn.functional import one_hot
from scipy.ndimage import center_of_mass
from PIL import Image
from collections import defaultdict
from sam2.build_sam import build_sam2_video_predictor

# Initialize predictor
# adjust config and checkpoint as needed to use larger model
# config = "sam2.1_hiera_s.yaml"
# config = "sam2.1_hiera_t.yaml"
config = "sam2.1_hiera_l.yaml"

# checkpoint =  os.path.join("sam2_parent", "checkpoints", "sam2.1_hiera_small.pt")
# checkpoint =  os.path.join("sam2_parent", "checkpoints", "sam2.1_hiera_tiny.pt")
checkpoint =  os.path.join("sam2_parent", "checkpoints", "sam2.1_hiera_large.pt")

predictor = build_sam2_video_predictor(config, checkpoint)

def unzip_samples(zip_filepath="samples.zip", extract_to_dir="samples"):
  """Unzipping samples, assuming there is a zip file named 'samples.zip' inside pwd."""
  with zipfile.ZipFile(zip_filepath, 'r') as zip_ref:
    zip_ref.extractall(extract_to_dir)  # Extracts all files
  print(f"Successfully unzipped {zip_filepath} to {extract_to_dir}")

def load_dataset(dataset_dir="samples", extract_mode=True):
  """Load the brain MRI dataset.
  One sample ID contains 4 images which correspond to the 4 different MRI modalities.
  This method return a dictionary {}"""
  # unzip the samples
  if extract_mode:
    unzip_samples(zip_filepath=dataset_dir+".zip", extract_to_dir=dataset_dir)

  # load MRI into patient id object consisting array of file identifiers
  # { patient_id: [mri1, mri2, mri3, ...] }
  patient_id = os.listdir(dataset_dir)
  test_data = {}
  for sn in patient_id:
    mri_path = os.path.join(dataset_dir, sn)
    mri_modalities = os.listdir(mri_path)
    test_data[sn] = mri_modalities

  # print(test_data)
  return test_data


def load_mri_numpy(img_path):
  img_data = nib.load(img_path).get_fdata()
  return img_data

def load_gt_mask(mask_path, slice_idx=-1):
  img_data = nib.load(mask_path).get_fdata()
  if slice_idx > -1:
    return img_data[:, :, slice_idx]
  else:
    return img_data

def binarize_mask_multiple_classes(mask, target_values):
  binary_mask = np.isin(mask, target_values).astype(np.uint8)
  return binary_mask


def convert_nifti_to_jpegs(nifti_path, output_dir="jpeg_slices"):
    """Converts a NIfTI file to a single folder of JPEG slices.

    Args:
        nifti_path (str): Path to the NIfTI (.nii.gz) file.
        output_dir (str): Directory to store all extracted slices.
    """
    img_data = nib.load(nifti_path).get_fdata()
    total_slices = img_data.shape[2]  # Get total number of slices

    # Remove and recreate the output directory to ensure it's fresh
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Extract and save all slices in a single folder
    for slice_idx in range(total_slices):
        slice_data = img_data[:, :, slice_idx]
        output_path = os.path.join(output_dir, f"{slice_idx:03d}.jpg")
        plt.imsave(output_path, slice_data, cmap='gray')

    print(f"Extracted {total_slices} slices into {output_dir}")


def select_frame(mri_img, mask_path, visualize=False):
    """Select a single frame based on the ground truth mask.

    - Chooses the slice with the largest NETC (Label 1).
    - If no NETC, falls back to ET (Label 3), then Edema (Label 2).

    Parameters:
    - mri_img: Path to the MRI image.
    - mask_path: Path to the segmentation mask.
    - visualize: Whether to visualize the selected slice.

    Returns:
    - selected_slice: Index of the selected slice.
    """
    # Load the segmentation mask
    mask_data = load_mri_numpy(mask_path)

    # Define label priority order
    label_priority = [1, 3, 2]  # NETC → ET → Edema

    # Step 1: Find the slice with the largest tumor region (following priority order)
    max_tumor_area = 0
    selected_slice = -1

    for label in label_priority:
        for z_idx in range(mask_data.shape[2]):
            axial_mask = mask_data[:, :, z_idx]
            tumor_area = np.sum(axial_mask == label)  # Count pixels of the specific label

            if tumor_area > max_tumor_area:
                max_tumor_area = tumor_area
                selected_slice = z_idx  # Store the slice index with the largest region

        if selected_slice != -1:
            break  # Stop searching if a valid slice is found

    if selected_slice == -1:  # No valid tumor region found
        print(f"No NETC, ET, or Edema found in {mask_path}")
        return None

    # Visualization
    if visualize:
        mri_data = nib.load(mri_img).get_fdata()
        plt.figure(figsize=(5, 5))
        plt.imshow(mri_data[:, :, selected_slice], cmap="gray")
        plt.title(f"Selected Slice {selected_slice}")
        plt.axis("off")
        plt.show()

    return selected_slice


def generate_prompt(mask_path, selected_frame_idx, prompt_mode=1):
  """Generate the prompt for each class in GT mask. This returns a list of prompts.
  """
  # load the mask
  mask_data = load_mri_numpy(mask_path)

  # select at the frame idx
  selected_mask = mask_data[:, :, selected_frame_idx]

  if prompt_mode == 1:
    """Prompt mode 1 - 1PN: 1 positive and 2 negatives"""
    point_coords, labels = create_points(selected_mask)
    return point_coords, labels

  elif prompt_mode == 2:
    """Prompt mode 2 - 2PN: 2 positives and 2 negatives"""
    point_coords, labels = create_points(selected_mask, total_points=2)

    return point_coords, labels

  elif prompt_mode == 3:
    """Prompt mode 3 - 3PN: 3 positives and 2 negatives"""
    point_coords, labels = create_points(selected_mask, total_points=3)

    return point_coords, labels

  elif prompt_mode == 4:
    """Prompt mode 4 - B: 1 bounding box"""
    # generated box is in the form of [xmin, ymin, xmax, ymax]
    generated_box = create_box(selected_mask)
    return generated_box

  elif prompt_mode == 5:
    """Prompt mode 5 - B1PN: 1 bounding box, 1 positive, and 2 negatives"""
    generated_box = create_box(selected_mask)
    point_coords, labels = create_points(selected_mask)
    return point_coords, labels, generated_box

  elif prompt_mode == 6:
    """Prompt mode 6 - B2PN: 1 bounding box, 2 positives, 2 negatives"""
    generated_box = create_box(selected_mask)
    point_coords, labels = create_points(selected_mask, total_points=2)
    return point_coords, labels, generated_box

  elif prompt_mode == 7:
    """Prompt mode 7 - B3PN: 1 bounding box, 3 positives, 2 negatives"""
    generated_box = create_box(selected_mask)
    point_coords, labels = create_points(selected_mask, total_points=3)
    return point_coords, labels, generated_box


def create_points(selected_mask, total_points=1, min_distance=10, min_neg_distance=5, max_retries=50):
    """
    Generate positive and negative point annotations for a given tumor segmentation mask.

    **Annotation Strategy:**
    - **Positive Points:**
      - The first point is selected from the largest **NETC (Label 1)** region.
      - If no NETC is found, fallback to **ET (Label 3)**, then **SNFH (Label 2)**.
      - Additional points are randomly placed inside the tumor mask, ensuring `min_distance` spacing.
    - **Negative Points:**
      - First, try placing **inside the GT bounding box but outside the tumor mask**.
      - If no valid points are found after `max_retries`, **fallback to picking negatives inside the brain mask**.

    Arguments:
    - selected_mask (numpy.ndarray): A 2D array representing the segmentation mask with labeled tumor regions.
    - total_points (int): Number of positive points to generate (default: 1).
    - min_distance (int): Minimum required distance between positive points (default: 10 pixels).
    - min_neg_distance (int): Minimum required distance between negative points (default: 5 pixels).
    - max_retries (int): Maximum attempts to find valid negative points before falling back (default: 50).

    Returns:
    - coords (numpy.ndarray): An array of selected point coordinates, formatted as `[[x1, y1], [x2, y2], ...]`.
    - labels (numpy.ndarray): An array of labels corresponding to each point (`1` for positive, `0` for negative`).
    """

    coords = []
    labels = []

    # Define tumor labels
    label_map = {"NETC": 1, "ET": 3, "SNFH": 2}

    def find_largest_region(mask, label):
        """Finds the largest connected component for a given label in the mask."""
        label_mask = (mask == label).astype(np.uint8)
        labeled_mask, num_labels = measure.label(label_mask, connectivity=2, return_num=True)
        region_props = measure.regionprops(labeled_mask)

        if not region_props:
            return None  # No valid region found

        # Return the largest region
        return max(region_props, key=lambda r: r.area)

    def is_too_close(x, y, existing_points, min_dist):
        """Checks if a point is too close to any existing point in the list."""
        for ex_x, ex_y in existing_points:
            if np.sqrt((x - ex_x) ** 2 + (y - ex_y) ** 2) < min_dist:
                return True
        return False

    # Step 1: Select the first positive point from the largest NETC (or fallback to ET, then SNFH)
    first_region = find_largest_region(selected_mask, label_map["NETC"]) or \
                   find_largest_region(selected_mask, label_map["ET"]) or \
                   find_largest_region(selected_mask, label_map["SNFH"])

    if not first_region:
        return np.array([]), np.array([])  # No valid tumor regions

    y, x = map(int, first_region.centroid)
    coords.append([x, y])
    labels.append(1)

    # Step 2: Generate additional positive points if needed
    tumor_indices = np.column_stack(np.where(selected_mask > 0))  # Get all tumor region coordinates
    retries = 0

    while len(coords) < total_points and retries < max_retries:
        y, x = tumor_indices[np.random.randint(0, len(tumor_indices))]  # Randomly select a tumor pixel

        if not is_too_close(x, y, coords, min_distance):
            coords.append([x, y])
            labels.append(1)
        retries += 1

    # Step 3: Compute the bounding box of the tumor region
    y_indices, x_indices = np.where(selected_mask > 0)

    if len(y_indices) == 0 or len(x_indices) == 0:
        return np.array(coords), np.array(labels)  # No valid tumor found

    x_min, x_max = np.min(x_indices), np.max(x_indices)
    y_min, y_max = np.min(y_indices), np.max(y_indices)

    # Step 4: Compute the whole brain mask to avoid black background
    brain_mask = (selected_mask >= 0).astype(np.uint8)
    brain_mask[selected_mask > 0] = 1  # Ensure tumor regions are still considered as part of the brain
    brain_indices = np.column_stack(np.where(brain_mask == 1))

    # Step 5: Generate Negative Points
    num_negative_points = 2
    negative_points_added = 0
    retries = 0

    while negative_points_added < num_negative_points:
        if retries < max_retries:
            x = np.random.randint(x_min, x_max)
            y = np.random.randint(y_min, y_max)

            if selected_mask[y, x] != 0:
                retries += 1
                continue
        else:
            y, x = brain_indices[np.random.randint(0, len(brain_indices))]

            if selected_mask[y, x] != 0:
                retries += 1
                continue

        if not is_too_close(x, y, coords, min_neg_distance):
            coords.append([x, y])
            labels.append(0)
            negative_points_added += 1
        retries += 1

    return np.array(coords), np.array(labels)


def create_box(mask):
    """Generates a box prompt from a binary mask, handling multi-dimensional masks.

    Args:
        mask (np.ndarray): A binary mask (can be multi-dimensional).

    Returns:
        np.ndarray: A bounding box prompt [x_min, y_min, x_max, y_max] in pixel coordinates.
                    Returns None if no object is found.
    """

    if not np.any(mask):
        return None

    # Find indices of non-zero elements, considering all dimensions
    indices = np.where(mask)

    # Get min/max across all dimensions to find the "outermost" box
    min_coords = [np.min(ind) for ind in indices]
    max_coords = [np.max(ind) for ind in indices]

    # For 2D box prompt, take the first two dimensions (x, y)
    x_min = min_coords[1]  # Assuming the second dimension is x (adjust if needed)
    y_min = min_coords[0]  # Assuming the first dimension is y (adjust if needed)
    x_max = max_coords[1]
    y_max = max_coords[0]

    return np.array([x_min, y_min, x_max, y_max])


def run_segmentation(path_to_jpeg_slices, initial_frame_idx, prompt_mode, point_coords=None, labels=None, generated_box=None, gt_mask=None):
  """
    This function run the initial segmentation of SAM2 predictor.
    arguments:
      path_to_jpeg_slices --> the path to the extracted jpeg slices
      initial_frame_idx --> the selected frame index of the MRI slice
      point_coords --> the point coordinates [[x,y], [x,y] ...]
      labels --> the labels that correspond to the point coords item, [1, 0] 1 for positive point 0 for negative point
      generated_box --> the box prompt coordinate [xmin, ymin, xmax, ymax]
  """
  points = np.array(point_coords, dtype=np.float32)
  if prompt_mode !=8:
    labels = np.array(labels, dtype=np.int8)
  box = np.array(generated_box, dtype=np.float32)

  with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16): # Use GPU if available
    # Note: predictor is referenced from the global variable
    state = predictor.init_state(video_path=path_to_jpeg_slices) # Initialize SAM2 state with the image directory path
    predictor.reset_state(state)  # Make sure to clean up the leftover memory bank

    # run initial segmentation
    if prompt_mode < 4:
      # point prompt setup
      frame_idx, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
        inference_state=state,
        frame_idx=initial_frame_idx,
        obj_id=1,
        points=points,
        labels=labels,
      )

    elif prompt_mode == 4:
      frame_idx, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
        inference_state=state,
        frame_idx=initial_frame_idx,
        obj_id=1,
        box=box
      )

    elif prompt_mode < 8:
      frame_idx, out_obj_ids, out_mask_logits = predictor.add_new_points_or_box(
        inference_state=state,
        frame_idx=initial_frame_idx,
        obj_id=1,
        points=points,
        labels=labels,
        box=box
      )

    else:
      # evaluate based on GT mask at selected idx
      gt_mask_data = load_gt_mask(gt_mask, initial_frame_idx)
      frame_idx, out_obj_ids, out_mask_logits = predictor.add_new_mask(
        inference_state=state,
        frame_idx=initial_frame_idx,
        obj_id=1,
        mask=gt_mask_data
      )

  return out_mask_logits, out_obj_ids, state


def propagate(inference_state, jpeg_slices_dir, path_to_gt_mask, chosen_frame_idx, direction, frame_stride=10, csv_filename='frame_metrics.csv'):
    """
    Args:
        inference_state: The initial inference state.
        jpeg_slices_dir: The directory containing the JPEG slices of the MRI.
        path_to_gt_mask: Path to the ground truth segmentation mask.
        chosen_frame_idx: The index of the chosen frame to propagate from.
        direction: Propagation direction, either "forward" or "backward".

    Returns:
        avg_iou: Average IoU score for the propagation.
        avg_dice: Average Dice score for the propagation.
        per_class_metrics: Dictionary containing average IoU and Dice per tumor class.
    """

    if direction not in ["forward", "backward"]:
        raise ValueError("Direction must be 'forward' or 'backward'")

    print(f"Propagating {direction}...")
    reverse = (direction == "backward")

    # Store per-class IoU and Dice values
    per_class_iou = {1: [], 2: [], 3: []}
    per_class_dice = {1: [], 2: [], 3: []}
    total_iou = []
    total_dice = []

    # Iterate over propagated frames
    for out_frame_idx, out_obj_ids, out_mask_logits in predictor.propagate_in_video(inference_state, reverse=reverse):
        for i, out_obj_id in enumerate(out_obj_ids):
            mask = (out_mask_logits[i] > 0.0).cpu().numpy()  # Convert logits to binary mask
            curr_gt_mask_slice = load_gt_mask(path_to_gt_mask, slice_idx=out_frame_idx)

            # Skip frames with an empty GT mask
            if np.sum(curr_gt_mask_slice) == 0:
                continue  # This correctly ignores empty slices

            # Compute IoU and Dice per label
            result = calculate_iou_dice(curr_gt_mask_slice, mask)

            for label in [1, 2, 3]:
                per_class_iou[label].append(result.get(f"seg_iou_label_{label}", 0.0))  # Use .get() to avoid KeyErrors
                per_class_dice[label].append(result.get(f"seg_dice_label_{label}", 0.0))

            # Collect the overall IoU/Dice ONLY from non-empty slices
            total_iou.append(result["seg_iou"])
            total_dice.append(result["seg_dice"])

    # Compute final per-class propagation scores
    per_class_metrics = {
        f"avg_iou_label_{label}": np.mean(per_class_iou[label]) if per_class_iou[label] else 0.0
        for label in [1, 2, 3]
    }
    per_class_metrics.update({
        f"avg_dice_label_{label}": np.mean(per_class_dice[label]) if per_class_dice[label] else 0.0
        for label in [1, 2, 3]
    })

    # Ensure per_class_metrics always contains all keys, even if empty
    for label in [1, 2, 3]:
        per_class_metrics.setdefault(f"avg_iou_label_{label}", 0.0)
        per_class_metrics.setdefault(f"avg_dice_label_{label}", 0.0)

    # Compute overall average IoU and Dice, ignoring empty slices
    avg_iou = np.mean(total_iou) if total_iou else 0.0
    avg_dice = np.mean(total_dice) if total_dice else 0.0

    print(f"[{direction.capitalize()} Propagation] Average IoU: {avg_iou:.4f}, Average Dice Score: {avg_dice:.4f}")
    print(f"Per-class IoU and Dice: {per_class_metrics}")

    return avg_iou, avg_dice, per_class_metrics


def calculate_iou_dice(gt_mask, predicted_mask, labels=[1, 2, 3], epsilon=1e-6):
    """
    Calculate overall IoU and Dice Score, and per-class IoU & Dice, using pixelwise comparison.

    Arguments:
    - gt_mask: 2D or 3D numpy array (ground truth mask with labeled regions)
    - predicted_mask: 2D or 3D numpy array (binary predicted segmentation mask)
    - labels: List of tumor class labels in the ground truth mask (default [1, 2, 3] for NETC, ET, Edema)
    - epsilon: Small value to prevent division by zero in Dice score

    Returns:
    - Dictionary containing overall IoU, Dice, and per-class IoU & Dice scores.
    """
    results = {}

    # Ensure gt_mask is integer and predicted_mask is binary (0 or 1)
    gt_mask = np.round(gt_mask).astype(int)
    predicted_mask = (predicted_mask > 0).astype(int)  # Ensure it's binary

    # Debugging: Print unique values
    # print("[Debug] Unique GT mask labels:", np.unique(gt_mask))

    # Compute overall IoU
    intersection = np.sum((gt_mask > 0) & (predicted_mask > 0))
    union = np.sum((gt_mask > 0) | (predicted_mask > 0))
    results["seg_iou"] = intersection / union if union > 0 else 0.0

    # Compute overall Dice Score
    results["seg_dice"] = (2.0 * intersection + epsilon) / (np.sum(gt_mask > 0) + np.sum(predicted_mask > 0) + epsilon)

    # Compute IoU and Dice per tumor class (pixelwise)
    for label in labels:
        gt_region = (gt_mask == label)  # Select pixels of this tumor class
        pred_region = (predicted_mask > 0)  # Any predicted segmentation counts as a match

        if np.sum(gt_region) == 0:
            results[f"seg_iou_label_{label}"] = 0.0
            results[f"seg_dice_label_{label}"] = 0.0
        else:
            intersection = np.sum(gt_region & pred_region)
            union = np.sum(gt_region) + np.sum(pred_region) - intersection

            iou = intersection / union if union > 0 else 0.0
            dice = (2.0 * intersection + epsilon) / (np.sum(gt_region) + np.sum(pred_region) + epsilon)

            results[f"seg_iou_label_{label}"] = iou
            results[f"seg_dice_label_{label}"] = dice

    return results

def iou(gt_mask, predicted_mask):
    gt_mask = gt_mask.astype(bool)
    predicted_mask = predicted_mask.astype(bool)
    a = np.sum(np.bitwise_and(predicted_mask, gt_mask))
    b = np.sum(predicted_mask) + np.sum(gt_mask) - a
    if np.sum(gt_mask) == 0: return -1
    else:
        return a / b

def dice_score(gt_mask, predicted_mask, epsilon=1e-6):
    gt_mask = gt_mask.astype(bool)
    predicted_mask = predicted_mask.astype(bool)
    intersection = np.sum(gt_mask & predicted_mask)
    union = np.sum(gt_mask) + np.sum(predicted_mask)
    return (2.0 * intersection + epsilon) / (union + epsilon)

def write_to_csv(patient_id, modality, prompt_mode, seg_iou, seg_dice,
                 seg_iou_label_1, seg_dice_label_1, seg_iou_label_2, seg_dice_label_2, seg_iou_label_3, seg_dice_label_3,
                 iou_fwd, dice_fwd, iou_bwd, dice_bwd, iou_avg, dice_avg,
                 avg_iou_label_1, avg_dice_label_1, avg_iou_label_2, avg_dice_label_2, avg_iou_label_3, avg_dice_label_3,
                 winner, filename="results.csv"):

    headers = [
        "Patient ID", "Modality", "Prompt Mode",
        "Initial Seg IoU", "Initial Seg Dice",
        "Initial IoU Label 1", "Initial Dice Label 1", "Initial IoU Label 2", "Initial Dice Label 2", "Initial IoU Label 3", "Initial Dice Label 3",
        "IoU Fwd", "Dice Fwd", "IoU Bwd", "Dice Bwd", "IoU Avg", "Dice Avg",
        "Avg IoU Label 1", "Avg Dice Label 1", "Avg IoU Label 2", "Avg Dice Label 2", "Avg IoU Label 3", "Avg Dice Label 3",
        "Winner"
    ]

    file_exists = os.path.isfile(filename)

    with open(filename, mode="a", newline="") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(headers)

        writer.writerow([
            patient_id, modality, prompt_mode,
            seg_iou, seg_dice,
            seg_iou_label_1, seg_dice_label_1, seg_iou_label_2, seg_dice_label_2, seg_iou_label_3, seg_dice_label_3,
            iou_fwd, dice_fwd, iou_bwd, dice_bwd, iou_avg, dice_avg,
            avg_iou_label_1, avg_dice_label_1, avg_iou_label_2, avg_dice_label_2, avg_iou_label_3, avg_dice_label_3,
            winner
        ])


# Load dataset -- cluster mode
if __name__ == "__main__":
    samples_dir = "sam2_50"
    test_data = load_dataset(dataset_dir=samples_dir, extract_mode=False)

    for patient_id in test_data:
        mri_list = test_data[patient_id]

        # Skip empty samples
        if len(mri_list) == 0:
            continue

        for mri in mri_list:
            if mri == "seg.nii.gz":
                continue

            # Define full path for MRI and GT mask
            path_to_mri = os.path.join(samples_dir, patient_id, mri)
            path_to_gt_mask = os.path.join(samples_dir, patient_id, "seg.nii.gz")

            print(f"Working on {path_to_mri}")

            # STEP 1: INITIAL FRAME SELECTION
            initial_frame_idx = select_frame(path_to_mri, mask_path=path_to_gt_mask, visualize=False)

            # STEP 2: EXTRACT CURRENT MRI TO JPEG SLICES
            convert_nifti_to_jpegs(path_to_mri)

            # STEP 3: PROMPT SIMULATION
            total_prompts = 8  # Adjust as needed

            for i in range(total_prompts):
                current_prompt_mode = i + 1
                print(f"\nRunning {path_to_mri} with prompt {current_prompt_mode}")

                # Generate prompt
                if current_prompt_mode < 4:
                    point_coords, labels = generate_prompt(path_to_gt_mask, initial_frame_idx, prompt_mode=current_prompt_mode)
                    generated_box = []
                elif current_prompt_mode == 4:
                    generated_box = generate_prompt(path_to_gt_mask, initial_frame_idx, prompt_mode=current_prompt_mode)
                    point_coords, labels = [], []
                elif current_prompt_mode < 8:
                    point_coords, labels, generated_box = generate_prompt(path_to_gt_mask, initial_frame_idx, prompt_mode=current_prompt_mode)
                elif current_prompt_mode == 8:
                    # Special case for prompt 8: segmentation runs differently
                    point_coords, labels, generated_box = [], [], []

                # STEP 4: INITIAL SEGMENTATION
                if current_prompt_mode == 8:
                    out_mask_logits, out_obj_ids, state = run_segmentation("jpeg_slices", initial_frame_idx, current_prompt_mode, gt_mask=path_to_gt_mask)
                else:
                    out_mask_logits, out_obj_ids, state = run_segmentation("jpeg_slices", initial_frame_idx, current_prompt_mode,
                                                                          point_coords=point_coords, labels=labels, generated_box=generated_box)
                predicted_mask = (out_mask_logits > 0).cpu().numpy()
                gt_mask = load_gt_mask(path_to_gt_mask, initial_frame_idx)

                # Compute IoU/Dice for initial segmentation
                result = calculate_iou_dice(gt_mask, predicted_mask)

                # STEP 5: PROPAGATION (FORWARD)
                iou_fwd, dice_fwd, per_class_fwd = propagate(state, "jpeg_slices", path_to_gt_mask, initial_frame_idx, direction="forward")

                # Reset memory and re-run segmentation
                predictor.reset_state(state)
                if current_prompt_mode == 8:
                    out_mask_logits, out_obj_ids, state = run_segmentation("jpeg_slices", initial_frame_idx, current_prompt_mode, gt_mask=path_to_gt_mask)
                else:
                    out_mask_logits, out_obj_ids, state = run_segmentation("jpeg_slices", initial_frame_idx, current_prompt_mode,
                                                                          point_coords=point_coords, labels=labels, generated_box=generated_box)

                # STEP 5: PROPAGATION (BACKWARD)
                iou_bwd, dice_bwd, per_class_bwd = propagate(state, "jpeg_slices", path_to_gt_mask, initial_frame_idx, direction="backward")

                # Compute final averaged per-class propagation scores
                per_class = {
                    f"iou_label_{label}": (per_class_fwd[f"avg_iou_label_{label}"] + per_class_bwd[f"avg_iou_label_{label}"]) / 2
                    for label in [1, 2, 3]
                }
                per_class.update({
                    f"dice_label_{label}": (per_class_fwd[f"avg_dice_label_{label}"] + per_class_bwd[f"avg_dice_label_{label}"]) / 2
                    for label in [1, 2, 3]
                })

                # Compute final average IoU/Dice
                iou_avg = (iou_fwd + iou_bwd) / 2
                dice_avg = (dice_fwd + dice_bwd) / 2

                # Determine winner
                winner = "tie" if abs(iou_fwd - iou_bwd) < 0.01 and abs(dice_fwd - dice_bwd) < 0.01 else ("forward" if iou_fwd > iou_bwd and dice_fwd > dice_bwd else "backward")

                # STEP 6: LOG RESULTS TO CSV
                save_path = os.path.join("evaluations", "results.csv")
                write_to_csv(
                    patient_id, mri.split(".")[0], current_prompt_mode,
                    result["seg_iou"], result["seg_dice"],
                    result["seg_iou_label_1"], result["seg_dice_label_1"],
                    result["seg_iou_label_2"], result["seg_dice_label_2"],
                    result["seg_iou_label_3"], result["seg_dice_label_3"],
                    iou_fwd, dice_fwd, iou_bwd, dice_bwd, iou_avg, dice_avg,
                    per_class["iou_label_1"], per_class["dice_label_1"],
                    per_class["iou_label_2"], per_class["dice_label_2"],
                    per_class["iou_label_3"], per_class["dice_label_3"],
                    winner,
                    filename=save_path
                )
