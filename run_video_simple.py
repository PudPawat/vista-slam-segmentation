#!/usr/bin/env python3

import torch
import numpy as np
from vista_slam.utils.slam_utils import FontColor, print_msg
from colorama import Fore
from vista_slam.slam import OnlineSLAM
import torch.backends.cudnn as cudnn
import rerun as rr
import cv2
import time, argparse, yaml, munch, os, tqdm

print=print_msg

def log_view(topic, cam_pose, img, pts3d, K, pts3d_mask,show_img=True, show_camera=True, pointmap=None, pointcloud=True, downsample=1.0):
    img_shape = img.shape[1:3]

    if K is None:
        K = np.eye(3, dtype=np.float32)
        K[0,0] = img_shape[1] / 2.0
        K[1,1] = img_shape[0] / 2.0
        K[0,2] = img_shape[1] / 2.0
        K[1,2] = img_shape[0] / 2.0

    img = (img+1.0)/2.0
    pose = cam_pose

    rr.log(f"world/est/{topic}",rr.Transform3D(translation=pose[:3,3], mat3x3=pose[:3,:3]))
    if show_camera:
        rr.log(f"world/est/{topic}/cam",
                rr.Pinhole(resolution=[img_shape[0], img_shape[1]],
                            image_from_camera=K,
                            camera_xyz=rr.ViewCoordinates.RDF
                            )
                )

    img = img.numpy().transpose(1,2,0)
    pts = pts3d[pts3d_mask]
    colors = img[pts3d_mask]

    # Downsample the pointcloud to save memory of visualization
    N = len(pts)
    downsample = max(0.0, min(1.0, downsample))
    if downsample < 1.0:
        idx = np.random.choice(N, int(N * downsample), replace=False)
        pts = pts[idx]
        colors = colors[idx]

    if pointcloud:
        rr.log(f"world/est/{topic}/points",rr.Points3D(pts,colors=colors,radii=0.002))

    if show_img and show_camera:
        img=(img*255).astype(np.uint8)
        if pointmap is not None:
            img = pointmap
        rr.log(f"world/est/{topic}/cam",rr.Image(img))


def rerun_vis_views(slam, show_all):
    est_poses = [None for _ in range(slam.view_num)]
    local_pcls = [None for _ in range(slam.view_num)]
    masks = [None for _ in range(slam.view_num)]

    if show_all:
        to_show = list(range(slam.view_num))
        for v in range(slam.view_num):
            rr.log(f"world/est/cam_{v}",rr.Clear(recursive=True))
    else:
        to_show = [slam.view_num-1]

    for v in to_show:
        view = slam.get_view(v)
        pose, depth, intri = view.pose, view.depth, view.intri

        pose = pose.cpu().numpy()
        from vista_slam.utils.slam_utils import compute_local_pointclouds
        pcl = compute_local_pointclouds(depth.unsqueeze(0),intri).squeeze(0)
        pointmap,_ = slam.get_pointmap_vis(v)
        if show_all:
            est_poses[v] = pose
            local_pcls[v] = pcl
            masks[v] = pcl[:,:,2]>0
        pcl = pcl.cpu().numpy()
        pcl_mask = pcl[:,:,2]>0
        k = intri.cpu().numpy()
        show_pointcloud = True
        log_view(f"cam_{v}",pose,
                slam.imgs[v],pcl,k,pcl_mask,show_img=False, show_camera=True, pointmap=pointmap, pointcloud=show_pointcloud,
                downsample=1.0)
    return est_poses, local_pcls, masks


def process_frame_for_slam(frame, frame_name):
    """Process a frame directly for SLAM input"""
    # Convert BGR to RGB using PIL instead of OpenCV to avoid numpy issues
    import PIL.Image as Image
    pil_img = Image.fromarray(frame)

    # Convert to RGB
    rgb_pil = pil_img.convert('RGB')
    frame_rgb = np.array(rgb_pil, dtype=np.uint8)

    # Convert to tensor and normalize like the original pipeline
    frame_tensor = torch.from_numpy(frame_rgb.astype(np.float32)).permute(2, 0, 1) / 255.0
    frame_tensor = (frame_tensor - 0.5) / 0.5  # Normalize to [-1, 1]

    # Convert to grayscale using PIL
    gray_pil = rgb_pil.convert('L')
    frame_gray = np.array(gray_pil, dtype=np.uint8)

    return frame_tensor, frame_gray


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config file")
    parser.add_argument("--video", type=str, required=True, help="Path to the input video file")
    parser.add_argument("--output", type=str, help="Path to the output folder, overrides the config file setting")
    parser.add_argument("--vis", action="store_true", help="Enable visualization, overrides the config file setting")
    parser.add_argument("--vis_save", action="store_true", help="Save visualization, overrides the config file setting")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging, overrides the config file setting")
    parser.add_argument("--max_frames", type=int, default=None, help="Maximum number of frames to process from video")

    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    if args.output is not None:
        cfg['output_dir'] = args.output
    if args.vis:
        cfg['rerun_vis'] = True
    if args.vis_save:
        cfg['rerun_save'] = True
    if args.verbose:
        cfg['verbose'] = True
    cfg['video_path'] = args.video
    cfg['keyframe_detection'] = 'flow'
    cfg['pgo_every'] = 50

    cfg = munch.Munch(cfg)

    # Use CUDA if available, otherwise CPU (but xformers requires CUDA)
    if cfg.device == "cuda" and not torch.cuda.is_available():
        print("Warning: CUDA requested but not available, falling back to CPU", color=FontColor.WARNING)
        cfg.device = "cpu"
    elif cfg.device != "cuda":
        # If device is not set to cuda, use cuda if available (required for xformers)
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"

    # fix the seed
    random_seed = cfg.random_seed
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)
    cudnn.benchmark = True

    output_folder = cfg.output_dir
    os.makedirs(output_folder, exist_ok=True)

    print("Initializing ViSTA-SLAM...", color=FontColor.INFO)
    slam = OnlineSLAM(
        ckpt_path=cfg.STA_pretrain_path ,
        vocab_path=cfg.vocab_path,
        verbose=cfg.verbose,
        max_view_num=cfg.max_view_num,
        neighbor_edge_num=cfg.neighbor_edge_num,
        loop_edge_num=cfg.loop_edge_num,
        loop_dist_min=cfg.loop_dist_min,
        loop_nms=cfg.loop_nms,
        loop_cand_thresh_neighbor=cfg.loop_cand_thresh_neighbor,
        conf_thres=cfg.point_conf_thres,
        rel_pose_thres=cfg.rel_pose_thres,
        flow_thres=cfg.flow_thres,
        pgo_every=cfg.pgo_every,
        live_mode=True,
        device=cfg.device
    )

    if cfg.rerun_vis or cfg.rerun_save:
        rr.init(f"slam",spawn=False)
        if cfg.rerun_save:
            rrd_path = os.path.join(output_folder, "rerun_recording.rrd")
            rr.save(rrd_path)
            print(f"Saving Rerun recording to: {rrd_path}", color=FontColor.INFO)
        if cfg.rerun_vis:
            rr.connect_grpc(cfg.rerun_url)
        rr.log(f"/world",rr.Transform3D())

    # Open video file
    cap = cv2.VideoCapture(cfg.video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {cfg.video_path}", color=FontColor.WARNING)
        exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video opened: {total_frames} frames at {fps} FPS, {width}x{height}", color=FontColor.INFO)

    max_frames = cfg.max_view_num if args.max_frames is None else min(cfg.max_view_num, args.max_frames)
    if max_frames > total_frames:
        max_frames = total_frames

    print(f"Processing up to {max_frames} frames", color=FontColor.INFO)

    first = True
    is_optimized = False
    t = 0

    pbar = tqdm.tqdm(total=max_frames, position=0,
                     bar_format=Fore.GREEN+"[Progress] "+Fore.RESET+"{percentage:3.0f}%|{bar}| [{n_fmt}/{total_fmt} frames]")

    read_data_time = 0

    while t < max_frames:
        pbar.n = int(t+1)
        pbar.refresh()

        read_start = time.time()
        ret, frame = cap.read()
        if not ret or frame is None:
            print(f"Failed to read frame {t}, ending video processing", color=FontColor.WARNING)
            break

        # Ensure frame is a proper numpy array for PIL
        frame = np.asarray(frame, dtype=np.uint8)

        # Process frame directly
        img_tensor, img_gray = process_frame_for_slam(frame, f"{t:06d}")
        read_data_time += time.time() - read_start

        # Check if this is a keyframe
        is_keyframe = slam.flow_tracker.compute_disparity(img_gray, visualize=False)

        if not is_keyframe:
            if t == max_frames - 1 and not is_optimized:
                print("Running final pose graph optimization...", color=FontColor.INFO)
                slam.pose_graph_optimize()
                torch.cuda.empty_cache()
                if cfg.rerun_vis or cfg.rerun_save:
                    rerun_vis_views(slam, show_all=True)
            t += 1
            continue

        # Prepare input for SLAM
        img_shape = torch.tensor([height, width]).unsqueeze(0)
        img = img_tensor.unsqueeze(0).to(slam.device)

        input_value = {'rgb':img, 'shape':img_shape, 'gray':img_gray, 'view_name':f"{t:06d}.png"}

        # Run SLAM step
        is_optimized = slam.step(input_value, force_pgo=(t == max_frames - 1))

        if first:
            first = False
            t += 1
            continue

        if slam.view_num > cfg.max_view_num:
            print(f"Max view number {cfg.max_view_num} reached, stopping", color=FontColor.WARNING)
            slam.pose_graph_optimize()
            is_optimized = True
            torch.cuda.empty_cache()
            break

        # Update visualization (log every keyframe, not just when optimized)
        if cfg.rerun_vis or cfg.rerun_save:
            rr.set_time("index", sequence=t)
            # Log visualization for current state (show_all=False shows only latest, True shows all)
            rerun_vis_views(slam, show_all=is_optimized)

        t += 1

    pbar.close()
    cap.release()

    print(f"Total keyframes detected: {slam.view_num}", color=FontColor.INFO)

    time_dict = slam.get_time_dict()
    time_dict['prepare_data'] = read_data_time
    time_dict['total'] = time_dict['total'] + read_data_time
    print(f"Total time spent: {time_dict['total']:.1f} s", color=FontColor.INFO)
    if slam.verbose:
        print(f"Time breakdown: {time_dict}", color=FontColor.INFO)

    if cfg.rerun_vis or cfg.rerun_save:
        rr.disconnect()
        if cfg.rerun_save:
            rrd_path = os.path.join(output_folder, "rerun_recording.rrd")
            if os.path.exists(rrd_path):
                file_size = os.path.getsize(rrd_path) / (1024 * 1024)  # Size in MB
                print(f"Rerun recording saved: {rrd_path} ({file_size:.2f} MB)", color=FontColor.INFO)
            else:
                print(f"Warning: Rerun recording file not found at {rrd_path}", color=FontColor.WARNING)

    print(f"Saving results to {output_folder} ...", color=FontColor.INFO, end=" ")
    slam.save_data_all(f"{output_folder}",
                        save_view_graph=True, traj_name_postfix=None,
                        save_poses=True, save_images=True, save_scales=True,
                        save_depths=True, save_intrinsics=True,
                        save_confs=True, save_ply=True,
                        gt_poses=None, gt_depths=None, gt_intrinsics=None)
    print("Done!", color=FontColor.INFO)



