# import torch
# import argparse
# import os
# import cv2
# import yaml
# import numpy as np
# from models.yolo import YOLOV1
# # We import VOCDataset just to get the class names mapping easily
# from dataset.voc import VOCDataset 
# from utils.visualization_utils import visualize

# device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# def convert_yolo_pred_x1y1x2y2(yolo_pred, S, B, C, use_sigmoid=False):
#     """
#     Decodes the raw tensor output from the model into 
#     bounding boxes (x1, y1, x2, y2), confidence scores, and class labels.
#     """
#     out = yolo_pred.reshape((S, S, 5 * B + C))
#     if use_sigmoid:
#         out[..., :5 * B] = torch.sigmoid(out[..., :5 * B])
    
#     out = torch.clamp(out, min=0., max=1.)
#     class_score, class_idx = torch.max(out[..., 5 * B:], dim=-1)

#     shifts_x = torch.arange(0, S, dtype=torch.int32, device=out.device) * 1 / float(S)
#     shifts_y = torch.arange(0, S, dtype=torch.int32, device=out.device) * 1 / float(S)
#     shifts_y, shifts_x = torch.meshgrid(shifts_y, shifts_x, indexing="ij")

#     boxes = []
#     confidences = []
#     labels = []
    
#     for box_idx in range(B):
#         # Decode Center (x, y) and Width/Height (w, h)
#         # Formula: center = (offset + grid_index) / S
#         # Formula: size = box_prediction^2 (if using square root assumption)
        
#         box_x = (out[..., box_idx * 5] * 1 / float(S) + shifts_x)
#         box_y = (out[..., 1 + box_idx * 5] * 1 / float(S) + shifts_y)
        
#         # Note: The model predicts sqrt(w) and sqrt(h), so we square it back
#         box_w = torch.square(out[..., 2 + box_idx * 5])
#         box_h = torch.square(out[..., 3 + box_idx * 5])

#         # Convert (center_x, center_y, w, h) -> (x1, y1, x2, y2)
#         boxes_x1 = (box_x - 0.5 * box_w).reshape(-1, 1)
#         boxes_y1 = (box_y - 0.5 * box_h).reshape(-1, 1)
#         boxes_x2 = (box_x + 0.5 * box_w).reshape(-1, 1)
#         boxes_y2 = (box_y + 0.5 * box_h).reshape(-1, 1)

#         boxes.append(torch.cat([boxes_x1, boxes_y1, boxes_x2, boxes_y2], dim=-1))
#         confidences.append((out[..., 4 + box_idx * 5] * class_score).reshape(-1))
#         labels.append(class_idx.reshape(-1))

#     boxes = torch.cat(boxes, dim=0)
#     scores = torch.cat(confidences, dim=0)
#     labels = torch.cat(labels, dim=0)
    
#     return boxes, scores, labels

# def predict_single_image(args):
#     # 1. Load Configuration
#     with open(args.config_path, 'r') as file:
#         config = yaml.safe_load(file)
    
#     dataset_config = config['dataset_params']
#     model_config = config['model_params']
#     train_config = config['train_params']

#     # 2. Setup Model
#     print("Loading model...")
#     yolo_model = YOLOV1(im_size=dataset_config['im_size'],
#                         num_classes=dataset_config['num_classes'],
#                         model_config=model_config)
#     yolo_model.eval()
#     yolo_model.to(device)

#     # 3. Load Checkpoint
#     ckpt_path = os.path.join(train_config['task_name'], train_config['ckpt_name'])
#     if not os.path.exists(ckpt_path):
#         raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}. Train the model first!")
        
#     checkpoint = torch.load(ckpt_path, map_location=device)
#     if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
#         yolo_model.load_state_dict(checkpoint['model_state_dict'])
#     else:
#         yolo_model.load_state_dict(checkpoint)
#     print("Model loaded successfully.")

#     # 4. Load Class Names (using VOCDataset helper or hardcoded)
#     # This creates a dummy dataset just to get the idx2label dictionary
#     voc_dummy = VOCDataset('test', im_sets=dataset_config['test_im_sets'])
#     class_names = voc_dummy.idx2label

#     # 5. Preprocess Image
#     if not os.path.exists(args.image_path):
#         raise FileNotFoundError(f"Image not found at {args.image_path}")

#     # Read image using OpenCV (BGR format)
#     original_img = cv2.imread(args.image_path)
#     h_orig, w_orig = original_img.shape[:2]

#     # Resize to model input size (448x448)
#     input_size = dataset_config['im_size']
#     img_resized = cv2.resize(original_img, (input_size, input_size))
    
#     # Convert to Tensor: (H, W, C) -> (C, H, W) and Normalize 0-1
#     # Note: We assume the model was trained with RGB images. 
#     # OpenCV reads as BGR, so we convert BGR -> RGB.
#     img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
#     img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255.0)
#     img_tensor = img_tensor.unsqueeze(0).to(device) # Add batch dimension -> (1, 3, 448, 448)

#     # 6. Run Inference
#     print(f"Running inference on {args.image_path}...")
#     with torch.no_grad():
#         output = yolo_model(img_tensor)

#     # 7. Post-Process Outputs
#     boxes, scores, labels = convert_yolo_pred_x1y1x2y2(
#         output, 
#         S=yolo_model.S, 
#         B=yolo_model.B, 
#         C=yolo_model.C,
#         use_sigmoid=model_config['use_sigmoid']
#     )

#     # Filter by Confidence Threshold
#     conf_mask = scores > args.conf_thresh
#     boxes = boxes[conf_mask]
#     scores = scores[conf_mask]
#     labels = labels[conf_mask]

#     # Apply Non-Maximum Suppression (NMS)
#     keep_mask = torch.zeros_like(scores, dtype=torch.bool)
#     for class_id in torch.unique(labels):
#         curr_indices = torch.where(labels == class_id)[0]
#         curr_keep_indices = torch.ops.torchvision.nms(
#             boxes[curr_indices], 
#             scores[curr_indices], 
#             args.nms_thresh
#         )
#         keep_mask[curr_indices[curr_keep_indices]] = True
    
#     final_indices = torch.where(keep_mask)[0]
#     boxes = boxes[final_indices]
#     scores = scores[final_indices]
#     labels = labels[final_indices]

#     # 8. Scale Boxes Back to Original Image Dimensions
#     # The model predicts coordinates in 0-1 range.
#     # We multiply by original width/height to draw on the original image.
#     boxes[..., 0] *= w_orig # x1
#     boxes[..., 1] *= h_orig # y1
#     boxes[..., 2] *= w_orig # x2
#     boxes[..., 3] *= h_orig # y2

#     # 9. Visualize and Save
#     out_img = visualize(
#         image=original_img, # Draw on the original sized image
#         bboxes=boxes.detach().cpu().numpy(),
#         category_ids=labels.detach().cpu().numpy(),
#         category_id_to_name=class_names,
#         scores=scores.detach().cpu().numpy()
#     )

#     filename = os.path.basename(args.image_path)
#     save_path = f"prediction_{filename}"
#     cv2.imwrite(save_path, out_img)
#     print(f"Done! Prediction saved to: {os.path.abspath(save_path)}")

# if __name__ == '__main__':
#     parser = argparse.ArgumentParser(description='Run YOLOv1 Inference on a Single Image')
#     parser.add_argument('--image', dest='image_path', required=True, type=str, 
#                         help='Path to the input image')
#     parser.add_argument('--config', dest='config_path', default='config/voc.yaml', type=str,
#                         help='Path to the config file')
#     parser.add_argument('--conf', dest='conf_thresh', default=0.2, type=float,
#                         help='Confidence threshold for filtering predictions')
#     parser.add_argument('--nms', dest='nms_thresh', default=0.5, type=float,
#                         help='NMS threshold')
    
#     args = parser.parse_args()
#     predict_single_image(args)
import torch
import argparse
import os
import cv2
import yaml
import numpy as np
from tqdm import tqdm
from models.yolo import YOLOV1
from dataset.voc import VOCDataset 
from utils.visualization_utils import visualize

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if torch.backends.mps.is_available():
    device = torch.device('mps')

def convert_yolo_pred_x1y1x2y2(yolo_pred, S, B, C, use_sigmoid=False):
    """
    Decodes the raw tensor output from the model into 
    bounding boxes (x1, y1, x2, y2), confidence scores, and class labels.
    """
    out = yolo_pred.reshape((S, S, 5 * B + C))
    if use_sigmoid:
        out[..., :5 * B] = torch.sigmoid(out[..., :5 * B])
    
    out = torch.clamp(out, min=0., max=1.)
    class_score, class_idx = torch.max(out[..., 5 * B:], dim=-1)

    shifts_x = torch.arange(0, S, dtype=torch.int32, device=out.device) * 1 / float(S)
    shifts_y = torch.arange(0, S, dtype=torch.int32, device=out.device) * 1 / float(S)
    shifts_y, shifts_x = torch.meshgrid(shifts_y, shifts_x, indexing="ij")

    boxes = []
    confidences = []
    labels = []
    
    for box_idx in range(B):
        # Decode Center (x, y) and Width/Height (w, h)
        box_x = (out[..., box_idx * 5] * 1 / float(S) + shifts_x)
        box_y = (out[..., 1 + box_idx * 5] * 1 / float(S) + shifts_y)
        
        box_w = torch.square(out[..., 2 + box_idx * 5])
        box_h = torch.square(out[..., 3 + box_idx * 5])

        # Convert (center_x, center_y, w, h) -> (x1, y1, x2, y2)
        boxes_x1 = (box_x - 0.5 * box_w).reshape(-1, 1)
        boxes_y1 = (box_y - 0.5 * box_h).reshape(-1, 1)
        boxes_x2 = (box_x + 0.5 * box_w).reshape(-1, 1)
        boxes_y2 = (box_y + 0.5 * box_h).reshape(-1, 1)

        boxes.append(torch.cat([boxes_x1, boxes_y1, boxes_x2, boxes_y2], dim=-1))
        confidences.append((out[..., 4 + box_idx * 5] * class_score).reshape(-1))
        labels.append(class_idx.reshape(-1))

    boxes = torch.cat(boxes, dim=0)
    scores = torch.cat(confidences, dim=0)
    labels = torch.cat(labels, dim=0)
    
    return boxes, scores, labels

def process_frame(frame, model, config, class_names, args):
    """
    Helper function to process a single frame (used for both image and video)
    Returns the visualized frame with bounding boxes.
    """
    h_orig, w_orig = frame.shape[:2]
    input_size = config['dataset_params']['im_size']

    # Preprocess
    img_resized = cv2.resize(frame, (input_size, input_size))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255.0)
    img_tensor = img_tensor.unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        output = model(img_tensor)

    # Post-Process
    boxes, scores, labels = convert_yolo_pred_x1y1x2y2(
        output, 
        S=model.S, B=model.B, C=model.C,
        use_sigmoid=config['model_params']['use_sigmoid']
    )

    # Filter & NMS
    conf_mask = scores > args.conf_thresh
    boxes = boxes[conf_mask]
    scores = scores[conf_mask]
    labels = labels[conf_mask]

    keep_mask = torch.zeros_like(scores, dtype=torch.bool)
    for class_id in torch.unique(labels):
        curr_indices = torch.where(labels == class_id)[0]
        curr_keep_indices = torch.ops.torchvision.nms(
            boxes[curr_indices], scores[curr_indices], args.nms_thresh
        )
        keep_mask[curr_indices[curr_keep_indices]] = True
    
    final_indices = torch.where(keep_mask)[0]
    boxes = boxes[final_indices]
    scores = scores[final_indices]
    labels = labels[final_indices]

    # Scale boxes back to original dimensions
    boxes[..., 0] *= w_orig
    boxes[..., 1] *= h_orig
    boxes[..., 2] *= w_orig
    boxes[..., 3] *= h_orig

    # Visualize
    out_img = visualize(
        image=frame,
        bboxes=boxes.detach().cpu().numpy(),
        category_ids=labels.detach().cpu().numpy(),
        category_id_to_name=class_names,
        scores=scores.detach().cpu().numpy()
    )
    return out_img

def run_inference(args):
    # --- Setup Output Directories ---
    base_output = 'output'
    img_output_dir = os.path.join(base_output, 'images')
    vid_output_dir = os.path.join(base_output, 'videos')

    os.makedirs(img_output_dir, exist_ok=True)
    os.makedirs(vid_output_dir, exist_ok=True)

    # --- Load Config & Model ---
    with open(args.config_path, 'r') as file:
        config = yaml.safe_load(file)
    
    print(f"Loading model on {device}...")
    yolo_model = YOLOV1(im_size=config['dataset_params']['im_size'],
                        num_classes=config['dataset_params']['num_classes'],
                        model_config=config['model_params'])
    yolo_model.eval()
    yolo_model.to(device)

    ckpt_path = os.path.join(config['train_params']['task_name'], config['train_params']['ckpt_name'])
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")
        
    checkpoint = torch.load(ckpt_path, map_location=device)
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        yolo_model.load_state_dict(checkpoint['model_state_dict'])
    else:
        yolo_model.load_state_dict(checkpoint)
    
    # Get class names
    voc_dummy = VOCDataset('test', im_sets=config['dataset_params']['test_im_sets'])
    class_names = voc_dummy.idx2label

    # --- Processing ---
    
    if args.image_path:
        # === IMAGE MODE ===
        if not os.path.exists(args.image_path):
            raise FileNotFoundError(f"Image not found: {args.image_path}")
            
        print(f"Processing image: {args.image_path}")
        frame = cv2.imread(args.image_path)
        if frame is None:
            raise ValueError("Could not read image.")
        
        result_img = process_frame(frame, yolo_model, config, class_names, args)
        
        filename = os.path.basename(args.image_path)
        # Save to output/images/
        save_path = os.path.join(img_output_dir, f"pred_{filename}")
        
        cv2.imwrite(save_path, result_img)
        print(f"Saved to: {os.path.abspath(save_path)}")

    elif args.video_path:
        # === VIDEO MODE ===
        if not os.path.exists(args.video_path):
            raise FileNotFoundError(f"Video not found: {args.video_path}")
            
        print(f"Processing video: {args.video_path}")
        cap = cv2.VideoCapture(args.video_path)
        if not cap.isOpened():
            raise IOError("Cannot open video file.")

        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps    = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        filename = os.path.basename(args.video_path)
        # Save to output/videos/
        save_path = os.path.join(vid_output_dir, f"pred_{filename}")
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_video = cv2.VideoWriter(save_path, fourcc, fps, (width, height))

        for _ in tqdm(range(total_frames), desc="Frames"):
            ret, frame = cap.read()
            if not ret:
                break
            
            result_frame = process_frame(frame, yolo_model, config, class_names, args)
            out_video.write(result_frame)

        cap.release()
        out_video.release()
        print(f"Saved video to: {os.path.abspath(save_path)}")

    cv2.destroyAllWindows()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run YOLOv1 Inference')
    
    # Mutually Exclusive Group
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--image', dest='image_path', type=str, help='Path to an input image')
    group.add_argument('--video', dest='video_path', type=str, help='Path to an input video')

    parser.add_argument('--config', dest='config_path', default='config/voc.yaml', type=str,
                        help='Path to the config file')
    parser.add_argument('--conf', dest='conf_thresh', default=0.2, type=float,
                        help='Confidence threshold')
    parser.add_argument('--nms', dest='nms_thresh', default=0.5, type=float,
                        help='NMS threshold')
    
    args = parser.parse_args()
    run_inference(args)