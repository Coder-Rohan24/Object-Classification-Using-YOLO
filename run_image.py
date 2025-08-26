import onnxruntime as ort
import numpy as np
import cv2
import time
import argparse
import os
from glob import glob

# Load class names from config file if available
def load_class_names(class_file):
    if os.path.exists(class_file):
        with open(class_file, 'r') as f:
            return {i: name.strip() for i, name in enumerate(f.readlines())}
    # fallback to default COCO classes
    return {0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench', 14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack', 25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee', 30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite', 34: 'baseball bat', 35: 'baseball glove', 36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 39: 'bottle', 40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 44: 'spoon', 45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich', 49: 'orange', 50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza', 54: 'donut', 55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant', 59: 'bed', 60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave', 69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book', 74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier', 79: 'toothbrush'}

def apply_masks_and_draw(nms_output, individual_masks, image, fps, original_width, original_height, input_width, input_height, class_names, save_path=None):
    """
    Applies masks to the input image, draws bounding boxes, and displays the FPS.
    
    Args:
        nms_output (np.array): Array of NMS outputs containing bounding boxes and class scores.
        individual_masks (np.array): Array of final masks for detected objects.
        image (np.array): Original image from the video frame.
        fps (float): Frames per second for display.
        original_width (int): Width of the original input image.
        original_height (int): Height of the original input image.
        input_width (int): Width of the model input.
        input_height (int): Height of the model input.
    """
    scale_x = original_width / input_width
    scale_y = original_height / input_height

    # Iterate over each detection
    for i, detection in enumerate(nms_output):
        # Parse the bounding box and rescale to the original image size
        xc, yc, w, h = map(int, detection[:4])
        xc = int(xc * scale_x)
        yc = int(yc * scale_y)
        w = int(w * scale_x)
        h = int(h * scale_y)
        
        cls = detection[5]
        conf = detection[4]

        xmin = max(0, xc - w // 2)
        ymin = max(0, yc - h // 2)
        xmax = min(original_width, xc + w // 2)
        ymax = min(original_height, yc + h // 2)

        score = detection[4]
        class_id = int(detection[5])

        # Add class name using cls
        class_name = class_names.get(class_id, 'Unknown')  # Get class name from the dictionary

        # Resize the individual mask to the original image size
        individual_mask_resized = cv2.resize(individual_masks[i], (original_width, original_height))

        # Apply a threshold to create a binary mask
        _, mask_binary = cv2.threshold(individual_mask_resized, 0.5, 1, cv2.THRESH_BINARY)

        # Convert binary mask to uint8 for visualization
        mask_binary = (mask_binary * 255).astype(np.uint8)

        # Extract the mask region for the current detection
        mask_region = mask_binary[ymin:ymax, xmin:xmax]

        # Create an overlay for the mask
        mask_overlay = np.zeros_like(image, dtype=np.uint8)
        mask_overlay[ymin:ymax, xmin:xmax, 1] = mask_region  # Apply mask to the green channel

        # Blend the original image with the mask overlay
        image = cv2.addWeighted(image, 1.0, mask_overlay, 0.5, 0)

        # Draw the bounding box
        cv2.rectangle(image, (xmin, ymin), (xmax, ymax), color=(255, 0, 0), thickness=2)
        cv2.putText(image, f'Class {class_name} - {score:.2f}', (xmin, ymin - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Display FPS on the top-left corner
    cv2.putText(image, f'FPS: {fps:.2f}', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2, cv2.LINE_AA)
    
    # Display the result
    if save_path:
        cv2.imwrite(save_path, image)
    cv2.imshow('Result', image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def process_image(image_path, args, class_names, session, inname):
    model_input_width = args.input_width
    model_input_height = args.input_height
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Unable to load image {image_path}.")
        return
    image = cv2.resize(image, (800, 800))
    original_height, original_width = image.shape[:2]
    start_time = time.time()
    resized_image = cv2.resize(image, (model_input_width, model_input_height))
    rgb_image = cv2.cvtColor(resized_image, cv2.COLOR_BGR2RGB)
    inp = {inname[0]: rgb_image}
    try:
        outputs = session.run(['nms_output_with_scaled_boxes_and_masks', 'final_masks', 'input_image_mask'], inp)
        nms_output_with_scaled_boxes_and_masks = outputs[0]
        final_masks = outputs[1]
        if nms_output_with_scaled_boxes_and_masks.shape[0] != 0:
            end_time = time.time()
            fps = 1 / (end_time - start_time)
            save_path = None
            if args.save_output:
                os.makedirs(args.save_output, exist_ok=True)
                base_name = os.path.basename(image_path)
                save_path = os.path.join(args.save_output, f"result_{base_name}")
            apply_masks_and_draw(nms_output_with_scaled_boxes_and_masks, final_masks, image, fps, original_width, original_height, model_input_width, model_input_height, class_names, save_path)
        else:
            print(f"No objects detected in {image_path}.")
            cv2.imshow('Result', image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    except Exception as e:
        print(f"Error during inference on {image_path}: {e}")
        cv2.imshow('Result', image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

def main(args):
    """
    Main function to handle image input, ONNX model inference, and applying masks.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.
    """

    # Load class names
    class_names = load_class_names(args.class_file)

    # Select provider
    providers = [args.provider]
    session_options = ort.SessionOptions()
    session_options.log_severity_level = 4
    try:
        session = ort.InferenceSession(str(args.model), providers=providers, sess_options=session_options)
    except Exception as e:
        print(f"Error loading ONNX model: {e}")
        return
    inname = [i.name for i in session.get_inputs()]

    # Batch or single image
    if args.image_dir:
        image_paths = glob(os.path.join(args.image_dir, '*.*'))
        if not image_paths:
            print(f"No images found in directory {args.image_dir}")
            return
        for img_path in image_paths:
            process_image(img_path, args, class_names, session, inname)
    elif args.image:
        process_image(args.image, args, class_names, session, inname)
    else:
        print("Error: Please provide --image or --image-dir.")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Object detection and segmentation with ONNX model on images.")
    parser.add_argument('--model', type=str, required=True, help="Path to the ONNX model file.")
    parser.add_argument('--image', type=str, help="Path to the input image file.")
    parser.add_argument('--image-dir', type=str, help="Path to a directory of images for batch processing.")
    parser.add_argument('--input-width', type=int, default=640, help="Width of the model input. Default is 640.")
    parser.add_argument('--input-height', type=int, default=640, help="Height of the model input. Default is 640.")
    parser.add_argument('--class-file', type=str, default='classes.txt', help="Path to class names file.")
    parser.add_argument('--save-output', type=str, help="Directory to save output images.")
    parser.add_argument('--provider', type=str, default='CPUExecutionProvider', help="ONNX Runtime execution provider (e.g., CPUExecutionProvider, CUDAExecutionProvider).")
    args = parser.parse_args()
    main(args)
