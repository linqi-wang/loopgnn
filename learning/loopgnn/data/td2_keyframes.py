import glob
import os
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms as tvt
import tqdm
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation as R
from torch.utils.data import DataLoader, Dataset, Subset


def angle_between_rotations_quaternion(R1, R2):
    # Convert rotation matrices to quaternions
    q1 = R.from_matrix(R1).as_quat()  # [x, y, z, w]
    q2 = R.from_matrix(R2).as_quat()
    
    # Compute relative quaternion
    q_rel = R.from_quat(q2).inv() * R.from_quat(q1)
    
    # Extract the scalar part
    q_w = np.abs(q_rel.as_quat()[-1])
    
    # Compute angle
    angle = 2 * np.arccos(q_w)
    return angle


class TD2Keyframes(Dataset):
    """
    Wrapper class for a TartanDrive2 keyframes.

    :left_image_files: list of paths to the left image files
    :pred_pose_files: list of paths to the predicted pose files
    :gt_pose_files: list of paths to the ground truth pose files

    :keyframes: list of tuples containing the paths to the left image, predicted pose, and ground truth pose files
    """

    def __init__(self, folder: str, mode: str = "multi", kp_method: str = None, split: str = "train", dist_thresh: float = 0.2, angle_thresh: float = 18*np.pi/180, seqs: List[str] = [], cross_seq_loops: bool = False, scene_wise: bool = True, keyframe_stride: int = 1) -> None:
        """
        Args:
            folder (str): The folder containing the dataset.
            name (str): The name of the track.
            dist_thresh (float): The distance threshold for loop closure. Default is `4.0`.
            angle_thresh (float): The angle threshold for loop closure. Default is `30*np.pi/180`.
        """
        # 推断数据集名称：避免硬编码为 "td2" 导致路径错误
        # 典型 folder 形如 /.../data/HAUD1 或 /.../data/td2
        try:
            import os as _os
            self.dataset = str(_os.path.basename(_os.path.normpath(folder)))
        except Exception:
            self.dataset = "td2"
        self.folder: str = folder
        self.mode: str = mode
        self.sequences: List[str] = seqs
        self.scene_wise: bool = scene_wise
        self.cross_seq_loops: bool = cross_seq_loops
        self.split: str = split
        self._img_width = 1024 
        self._img_height = 544 
        self.load_pred_poses = False
        self.kp_method = kp_method
        # 关键帧下采样步长（>=1）：例如 3 表示每隔 3 帧取 1 帧
        try:
            self.keyframe_stride = max(1, int(keyframe_stride))
        except Exception:
            self.keyframe_stride = 1

        assert self.mode in ["single", "multi"], "Mode must be either 'single' or 'multi'."
        assert self.split in ["train", "test"], "Split must be either 'train' or 'test'."

        # 始终以字符串作为场景键，避免 Hydra 覆盖为整型时发生 KeyError（如 34 vs "34"）
        self.scene2id = {str(scene): i for i, scene in zip(range(len(self.sequences)), self.sequences)}
        self.id2scene = {v: str(k) for k, v in self.scene2id.items()}

        self.dist_thresh = dist_thresh
        self.angle_thresh = angle_thresh

        if self.scene_wise:
            _ = self._gather_all_data()
            self.keyframes = dict()
            for scene_idx, scene in enumerate(self.sequences):
                self.keyframes[scene_idx] = self._gather_single_scene([scene])
            # robust count: sum per-scene should equal unique files in left_image_files
            per_scene_sum = int(np.sum([len(self.keyframes[k]) for k in range(len(self.keyframes))]))
            unique_files = len(self.left_image_files)
            if per_scene_sum != unique_files:
                print(f"[warn] Sum of per-scene keyframes ({per_scene_sum}) != unique files ({unique_files}). Using unique files.")
                self.num_keyframes = unique_files
            else:
                self.num_keyframes = per_scene_sum
        else:
            self.keyframes = self._gather_all_data()
            self.num_keyframes = len(self.keyframes)
        print("---------------------------------------------")
        print(f"{split.capitalize()} sequence data loaded with {self.num_keyframes} keyframes:")
        self.global_desc = None

        if self.scene_wise:
            self.gt_loops = dict()
            self.gt_loop_matrix = dict()
            self.gt_loop_transforms = dict()    
            for scene_idx, scene in enumerate(self.sequences):                
                self.gt_loop_matrix[scene_idx] = np.zeros((len(self.keyframes[scene_idx]), len(self.keyframes[scene_idx])))
                self.gt_loop_transforms[scene_idx] = list()
                self.gt_loops[scene_idx] = list()
        else:
            self.gt_loops = list()
            self.gt_loop_transforms = list()
            self.gt_loop_matrix = np.zeros((len(self.keyframes), len(self.keyframes)))

        self._index_loops_cross() if self.cross_seq_loops else self._index_loops_within()
        self._init_pose_matrix()

        
        print("\n".join([f"  {seq}" for seq in self.sequences]))
        # print(f"Identified {len(self.gt_loops)} ground truth loop closures.")
        # print("left_image_files:", self.left_image_files)
        # print("gt_pose_files:", self.gt_pose_files)
        # print("abs_gt_pose_files:", self.abs_gt_pose_files)
        # print("len(left_image_files):", len(self.left_image_files))
        # print("len(gt_pose_files):", len(self.gt_pose_files))
        # print("len(abs_gt_pose_files):", len(self.abs_gt_pose_files))
        

    def _gather_all_data(self) -> List[Dict[str, Any]]:
        """
        Gather all the data from the given folder.
        """
        def _ordered_by_sequence(files: List[str]) -> List[str]:
            ordered: List[str] = []
            for scene in self.sequences:
                scene_str = str(scene)
                scene_files = [f for f in files if os.path.basename(os.path.dirname(f)) == scene_str]
                scene_files.sort()
                ordered.extend(scene_files)
            return ordered

        base_folder = self.folder
        split_subdir = os.path.join(self.folder, self.split)
        if os.path.isdir(split_subdir):
            base_folder = split_subdir

        if self.mode == "single":
            #self.left_image_files = glob.glob(os.path.join(base_folder, "*_image_left_color.png"))
            self.left_image_files = glob.glob(os.path.join(base_folder, "*_cam0.png"))
            self.pred_pose_files = glob.glob(os.path.join(base_folder, "*_ov_msckf_pose.npy")) if self.load_pred_poses else None
            self.gt_pose_files = glob.glob(os.path.join(base_folder, "*_gt_pose.npy"))
            self.abs_gt_pose_files = glob.glob(os.path.join(base_folder, "*_gt_abs_pose.npy"))
        
        elif self.mode == "multi":
            #self.left_image_files = glob.glob(os.path.join(base_folder, "*/*_image_left_color.png"))
            self.left_image_files = glob.glob(os.path.join(base_folder, "*/*_cam0.png"))
            self.pred_pose_files = glob.glob(os.path.join(base_folder, "*/*_ov_msckf_pose.npy")) if self.load_pred_poses else None
            self.gt_pose_files = glob.glob(os.path.join(base_folder, "*/*_gt_pose.npy"))
            self.abs_gt_pose_files = glob.glob(os.path.join(base_folder, "*/*_gt_abs_pose.npy"))

        # Keep only files whose parent directory name exactly matches one of the requested sequences
        def _parent_dir_name(p: str) -> str:
            return os.path.basename(os.path.dirname(p))

        seq_set = set([str(s) for s in self.sequences])
        self.left_image_files = [f for f in self.left_image_files if _parent_dir_name(f) in seq_set]
        self.pred_pose_files = [f for f in self.pred_pose_files if _parent_dir_name(f) in seq_set] if self.load_pred_poses else None
        self.gt_pose_files = [f for f in self.gt_pose_files if _parent_dir_name(f) in seq_set]
        self.abs_gt_pose_files = [f for f in self.abs_gt_pose_files if _parent_dir_name(f) in seq_set]

        print("len(left_image_files):", len(self.left_image_files))
        print("len(gt_pose_files):", len(self.gt_pose_files))
        print("len(abs_gt_pose_files):", len(self.abs_gt_pose_files))
        if len(self.left_image_files) > 0:
            print("Sample left_image_files:", self.left_image_files[:3])
        if len(self.gt_pose_files) > 0:
            print("Sample gt_pose_files:", self.gt_pose_files[:3])
        if len(self.abs_gt_pose_files) > 0:
            print("Sample abs_gt_pose_files:", self.abs_gt_pose_files[:3])
        assert len(self.left_image_files) == len(self.gt_pose_files) == len(self.abs_gt_pose_files) and len(self.left_image_files) > 0, f"Number of files is either zero or uneven"

        # Keep file order consistent with self.sequences to match the order used
        # later when concatenating per-scene descriptor caches and global VLADs.
        self.left_image_files = _ordered_by_sequence(self.left_image_files)
        self.pred_pose_files = _ordered_by_sequence(self.pred_pose_files) if self.load_pred_poses else None
        self.gt_pose_files = _ordered_by_sequence(self.gt_pose_files)
        self.abs_gt_pose_files = _ordered_by_sequence(self.abs_gt_pose_files)

        # 统计：各序列原始帧数（抽稀前）
        try:
            def _parent_dir_name(p: str) -> str:
                return os.path.basename(os.path.dirname(p))
            raw_counts = {}
            for f in self.left_image_files:
                s = _parent_dir_name(f)
                raw_counts[s] = raw_counts.get(s, 0) + 1
            self.raw_counts_per_scene = raw_counts
        except Exception:
            self.raw_counts_per_scene = {}

        # 可选：逐场景按步长下采样关键帧
        if self.keyframe_stride > 1:
            def _parent_dir_name(p: str) -> str:
                return os.path.basename(os.path.dirname(p))
            keep_idcs = []
            for scene in self.sequences:
                s = str(scene)
                idcs = [i for i, f in enumerate(self.left_image_files) if _parent_dir_name(f) == s]
                keep_idcs.extend(idcs[0:len(idcs):self.keyframe_stride])
            keep_idcs = sorted(keep_idcs)
            self.left_image_files = [self.left_image_files[i] for i in keep_idcs]
            self.pred_pose_files = [self.pred_pose_files[i] for i in keep_idcs] if self.load_pred_poses else None
            self.gt_pose_files = [self.gt_pose_files[i] for i in keep_idcs]
            self.abs_gt_pose_files = [self.abs_gt_pose_files[i] for i in keep_idcs]

        # 统计：各序列抽稀后的帧数
        try:
            def _parent_dir_name(p: str) -> str:
                return os.path.basename(os.path.dirname(p))
            after_counts = {}
            for f in self.left_image_files:
                s = _parent_dir_name(f)
                after_counts[s] = after_counts.get(s, 0) + 1
            self.after_stride_counts_per_scene = after_counts
        except Exception:
            self.after_stride_counts_per_scene = {}

        self.sample2scene = np.array([self.scene2id[f.split("/")[-2]] for f in self.left_image_files]) 
        #序列映射: sample2scene、scene_idx_offsets 用于在“全局索引”和“场景内索引”间转换
        self.scene_idx_offsets = [0] + [x + 1 for x in np.diff(self.sample2scene).nonzero()[0].tolist()] # diff takes the index "before" the diff

        if self.load_pred_poses:
            return [{"left_image": im, "pred_pose": pred, "gt_pose": gt, "abs_gt_pose": abs_gt} for im, pred, gt, abs_gt in zip(self.left_image_files, self.pred_pose_files, self.gt_pose_files, self.abs_gt_pose_files)]
        else:
            return [{"left_image": im, "gt_pose": gt, "abs_gt_pose": abs_gt} for im, gt, abs_gt in zip(self.left_image_files, self.gt_pose_files, self.abs_gt_pose_files)]
        

    def _gather_single_scene(self, seq: str | List[str]) -> List[Dict[str, Any]]:
        """
        Gather all the data of just a single scene.
        """
        # Accept a single scene name or a list with one item
        if isinstance(seq, list):
            targets = set([str(s) for s in seq])
        else:
            targets = {str(seq)}

        def _parent_dir_name(p: str) -> str:
            return os.path.basename(os.path.dirname(p))

        left_image_files = [f for f in self.left_image_files if _parent_dir_name(f) in targets]
        pred_pose_files = [f for f in self.pred_pose_files if _parent_dir_name(f) in targets] if self.load_pred_poses else None
        gt_pose_files = [f for f in self.gt_pose_files if _parent_dir_name(f) in targets]
        abs_gt_pose_files = [f for f in self.abs_gt_pose_files if _parent_dir_name(f) in targets]

        assert len(left_image_files) == len(gt_pose_files) == len(abs_gt_pose_files) and len(left_image_files) > 0, f"Number of files is either zero or uneven"

        # sort the data list
        left_image_files.sort()
        pred_pose_files.sort() if self.load_pred_poses else None
        gt_pose_files.sort()
        abs_gt_pose_files.sort()

        if self.load_pred_poses:
            return [{"left_image": im, "pred_pose": pred, "gt_pose": gt, "abs_gt_pose": abs_gt} for im, pred, gt, abs_gt in zip(left_image_files, pred_pose_files, gt_pose_files, abs_gt_pose_files)]
        else:
            return [{"left_image": im, "gt_pose": gt, "abs_gt_pose": abs_gt} for im, gt, abs_gt in zip(left_image_files, gt_pose_files, abs_gt_pose_files)]
        

    def _index_loops_within(self) -> None:
        """
        Extract all GT poses and find all poses that are pair-wise similar ones constituting loops.
        """

        # in case of test set we only consider poses within the same scene
        assert not self.cross_seq_loops, "Only considering loop closures within the same sequence."

        if self.scene_wise:
            for scene_idx, scene in tqdm.tqdm(enumerate(self.sequences), total=len(self.sequences), desc="Evaluating loops"):
                # Select poses strictly belonging to this scene by parent folder name
                def _parent_dir_name(p: str) -> str:
                    return os.path.basename(os.path.dirname(p))
                scene_pose_files = [pose for pose in self.abs_gt_pose_files if _parent_dir_name(pose) == str(scene)]
                gt_poses = [np.load(pose) for pose in scene_pose_files]

                gt_pos = np.array([pose[:3, 3] for pose in gt_poses])
                gt_ori = np.array([pose[:3, :3] for pose in gt_poses])

                pos_dist = cdist(gt_pos, gt_pos, 'euclidean')
                pos_pairs = np.argwhere(pos_dist < self.dist_thresh)

                for _, row in enumerate(pos_pairs):
                    i, j = row
                    if i != j:
                        angle = angle_between_rotations_quaternion(gt_ori[i], gt_ori[j])
                        if angle < self.angle_thresh:
                            # print(f"Angle between {i} and {j} is {angle}")
                            self.gt_loops[scene_idx].append((i, j))
                            self.gt_loop_transforms[scene_idx].append(np.linalg.inv(gt_poses[i]) @ gt_poses[j])
                            self.gt_loop_matrix[scene_idx][i, j] = 1
        
        else:
            for scene, idx_offset in tqdm.tqdm(zip(self.sequences, self.scene_idx_offsets), total=len(self.sequences), desc="Evaluating loops"):

                def _parent_dir_name(p: str) -> str:
                    return os.path.basename(os.path.dirname(p))
                scene_pose_files = [pose for pose in self.abs_gt_pose_files if _parent_dir_name(pose) == str(scene)]
                gt_poses = [np.load(pose) for pose in scene_pose_files]

                gt_pos = np.array([pose[:3, 3] for pose in gt_poses])
                gt_ori = np.array([pose[:3, :3] for pose in gt_poses])

                pos_dist = cdist(gt_pos, gt_pos, 'euclidean')
                pos_pairs = np.argwhere(pos_dist < self.dist_thresh)

                for _, row in enumerate(pos_pairs):
                    i, j = row
                    if i != j:
                        angle = angle_between_rotations_quaternion(gt_ori[i], gt_ori[j])
                        if angle < self.angle_thresh:
                            # print(f"Angle between {i} and {j} is {angle}")
                            self.gt_loops.append((i + idx_offset, j + idx_offset))
                            self.gt_loop_transforms.append(np.linalg.inv(gt_poses[i]) @ gt_poses[j])
                            self.gt_loop_matrix[i + idx_offset, j + idx_offset] = 1


    def _index_loops_cross(self) -> None:
        """
        Extract all GT poses and find all poses that are pair-wise similar ones constituting loops.
        """
        assert self.cross_seq_loops and not self.scene_wise, "Cross sequence loops can only be computed for non-scene-wise data."
        gt_poses = [np.load(pose) for pose in self.abs_gt_pose_files]

        gt_pos = np.array([pose[:3, 3] for pose in gt_poses])
        gt_ori = np.array([pose[:3, :3] for pose in gt_poses])

        pos_dist = cdist(gt_pos, gt_pos, 'euclidean')
        pos_pairs = np.argwhere(pos_dist < self.dist_thresh)

        for _, row in tqdm.tqdm(enumerate(pos_pairs), total=len(pos_pairs), desc="Evaluating loops"):
            i, j = row
            if i != j:
                angle = angle_between_rotations_quaternion(gt_ori[i], gt_ori[j])
                if angle < self.angle_thresh:
                    # print(f"Angle between {i} and {j} is {angle}")
                    self.gt_loops.append((i, j))
                    self.gt_loop_transforms.append(np.linalg.inv(gt_poses[i]) @ gt_poses[j])
                    self.gt_loop_matrix[i, j] = 1


    def __len__(self) -> int:
        """
        Returns:
            _ (int): The number of keyframes in the sequence.
        """
        return len(self.keyframes)
    
    def plot_all_trajectories(self) -> None:
        """
        Plot all trajectories in the sequence.
        """
        gt_poses = [np.load(pose) for pose in self.abs_gt_pose_files]

        gt_pos = np.array([pose[:3, 3] for pose in gt_poses])

        # create figure
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        # scatter in 2d
        ax.scatter(gt_pos[:, 0], gt_pos[:, 1], gt_pos[:, 2])
        # set xlim, ylim
        ax.set_xlim(np.min(gt_pos[:, 0]), np.max(gt_pos[:, 0]))
        ax.set_ylim(np.min(gt_pos[:, 1]), np.max(gt_pos[:, 1]))
        plt.savefig("trajectories.png")

    def generate_descriptors(self, extractor: None, num_kp: int = 2048, img_size: int = 512, device: str = "cuda", recompute: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Generate the keypoint descriptors for the given keyframes.

        Args:
            extractor (Any): The extractor to use for the keypoint descriptors.
            img_size (int): The size to resize the images to. Default is `512`.
            device (str): The device to use for the extraction. Default is `cuda`.
            recompute (bool): Whether to recompute the extracted features. Default is `False`.

        Returns:
            _ (Tuple[torch.Tensor, torch.Tensor]): The keypoint matrix and the descriptor matrix.
        """
        assert self.kp_method is not None, "Keypoint type must be specified."

        # 保存到 <project>/data/<dataset>/<kp_method>/<split>
        save_path = os.path.join("data", self.dataset, self.kp_method, self.split)
        os.makedirs(save_path, exist_ok=True)

        cache_ready = all(
            os.path.exists(os.path.join(save_path, f"{scene}_descriptors.pt"))
            and os.path.exists(os.path.join(save_path, f"{scene}_kp.pt"))
            for scene in self.sequences
        )

        if cache_ready and not recompute:
            print(f"Loading {self.split} descriptors from disk")
            self.desc_matrices, self.kp_matrices = list(), list()
            for scene in self.sequences:
                self.desc_matrices.append(torch.load(os.path.join(save_path, f"{scene}_descriptors.pt"), weights_only=True))
                self.kp_matrices.append(torch.load(os.path.join(save_path, f"{scene}_kp.pt"), weights_only=True))
            self.kp_descriptor_matrix = torch.cat(self.desc_matrices).to(device)
            self.kp_matrix = torch.cat(self.kp_matrices).to(device)
        else:    
            for scene in self.sequences:
                results = []
                # Only iterate indices for the current scene
                scene_indices = [i for i, f in enumerate(self.left_image_files) if f.split("/")[-2] == scene]
                for local_i in tqdm.tqdm(range(len(scene_indices)), total=len(scene_indices), desc=f"Extracting {self.split}/{self.kp_method}/{scene} descriptors"):
                    idx = scene_indices[local_i]
                    # 关闭下方清零：不再传 cut_below，统一交由各提取器默认（None）
                    img = extractor.load_image(self.left_image_files[idx], resize=img_size)
                    result = list(extractor.forward(img))
                    # fill up the num_kp rows with nans if less than num_kp keypoints are detected, or delete more than 2048 rows
                    if result[1].shape[0] < num_kp:
                        result[0] = torch.cat([result[0].to(device), torch.full((num_kp - result[0].shape[0], 2), float('nan')).to(device)]) # adding nans to kps
                        result[1] = torch.cat([result[1].to(device), torch.full((num_kp - result[1].shape[0], result[1].shape[1]), float('nan')).to(device)]) # adding nans to descs
                        assert result[0].shape[0] == num_kp and result[1].shape[0] == num_kp, f"Keypoints and descriptors do not match num_kp."
                    elif result[1].shape[0] > num_kp:
                        result[0] = result[0][:num_kp].to(device)
                        result[1] = result[1][:num_kp].to(device)
                    else:
                        result[0] = result[0].to(device)
                        result[1] = result[1].to(device)
                    results.append(result)
                self.scene_descriptor_matrix = torch.stack([results[i][1].cpu() for i in range(len(results))])
                self.scene_kp_matrix = torch.stack([results[i][0].cpu() for i in range(len(results))])
                torch.save(self.scene_descriptor_matrix.cpu(), os.path.join(save_path, f"{scene}_descriptors.pt"))
                torch.save(self.scene_kp_matrix.cpu(), os.path.join(save_path, f"{scene}_kp.pt"))
                del self.scene_descriptor_matrix, self.scene_kp_matrix
                del results

            # Directly load from disk again to check for usability
            self.desc_matrices, self.kp_matrices = list(), list()
            for scene in self.sequences:
                self.desc_matrices.append(torch.load(os.path.join(save_path, f"{scene}_descriptors.pt"), weights_only=True))
                self.kp_matrices.append(torch.load(os.path.join(save_path, f"{scene}_kp.pt"), weights_only=True))
            self.kp_descriptor_matrix = torch.cat(self.desc_matrices).to(device)
            self.kp_matrix = torch.cat(self.kp_matrices).to(device)
                
        return self.kp_descriptor_matrix, self.kp_matrix
        
    
    def load_kp_descriptors(self, path: str = None) -> None:
        """
        Load the descriptors with shape (num_images, num_descriptors, desc_dim) from disk.
        """
        if os.path.exists(os.path.join(path, self.dataset)):
            if self.scene_wise:
                self.kp_descriptor_matrix, self.kp_matrix = dict(), dict()
                for scene_idx, scene in enumerate(self.sequences):
                    self.kp_descriptor_matrix[scene_idx] = torch.load(os.path.join(path, self.dataset, self.kp_method, self.split, f"{scene}_descriptors.pt"), weights_only=True)
                    self.kp_matrix[scene_idx] = torch.load(os.path.join(path, self.dataset, self.kp_method, self.split, f"{scene}_kp.pt"), weights_only=True)
            else:
                self.desc_matrices, self.kp_matrices = list(), list()
                for scene in self.sequences:
                    self.desc_matrices.append(torch.load(os.path.join(path, self.dataset, self.kp_method, self.split, f"{scene}_descriptors.pt"), weights_only=True))
                    self.kp_matrices.append(torch.load(os.path.join(path, self.dataset, self.kp_method, self.split, f"{scene}_kp.pt"), weights_only=True))
                self.kp_descriptor_matrix = torch.cat(self.desc_matrices)
                self.kp_matrix = torch.cat(self.kp_matrices)

                # print(f"Loading {self.split} descriptors from disk")
                # self.kp_descriptor_matrix = torch.load(os.path.join(path, self.dataset, self.split, f"{self.dataset}_{self.split}_descriptors.pt"), weights_only=True)
                # self.kp_matrix = torch.load(os.path.join(path, self.dataset, f"{self.dataset}_{self.split}_kp.pt"), weights_only=True)
        else:
            raise ValueError("Path to descriptors does not exist.")

    def __getitem__(self, idx: int) -> Tuple[float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Access the data for the given index in the time-series.

        Args:
            idx (int): The index of the data to access.

        Returns:
            _ (Tuple[float, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor): The data for the given index. `timestamp, image, gps, imu, tartanvo`

        Note:
        The image is cropped and normalized for further processing. Use `image_left_color` for the original images.
        """

        left_image = np.load(self.keyframes[idx]["left_image"])
        pred_pose = np.load(self.keyframes[idx]["pred_pose"])
        gt_pose = np.load(self.keyframes[idx]["gt_pose"])

        return left_image, pred_pose, gt_pose
    
    def filter_keyframes(self, idcs: List[int]) -> Tuple[np.ndarray, List[Tuple[int, int]]]:
        """
        Mask the dataset with the given keyframe indices.

        Args:
            idcs (List[int]): The indices to keep in the dataset.
        """
        self.mask_idcs = idcs
        self.masked_keyframes = [self.keyframes[i] for i in idcs]
        self.mask_to_orig = {new_i: i for new_i, i in enumerate(idcs)}
        self.orig_to_mask = {i: new_i for new_i, i in enumerate(idcs)}

        # mask ground truth matrix
        self.masked_gt_loop_matrix = self.gt_loop_matrix[idcs][:, idcs]
        
        loop_idcs = self.masked_gt_loop_matrix.nonzero()
        self.masked_gt_loops = [(int(loop_idcs[0][i]), int(loop_idcs[1][i])) for i in range(len(loop_idcs[0]))]
        return self.masked_gt_loop_matrix, self.masked_gt_loops
    
    def _init_pose_matrix(self) -> None:
        """
        Get the pose matrix over all keyframes.
        """
        if self.scene_wise:
            self.pose_files, self.pose_matrix = dict(), dict()
            for scene_idx, scene in enumerate(self.sequences):
                self.pose_files[scene_idx] = [self.keyframes[scene_idx][i]["gt_pose"] for i in range(len(self.keyframes[scene_idx]))]
                self.pose_matrix[scene_idx] = np.array([np.load(pose_file) for pose_file in self.pose_files[scene_idx]]).reshape(-1, 4, 4)
        else:
            self.pose_files = [self.keyframes[i]["gt_pose"] for i in range(len(self.keyframes))]
            self.pose_matrix = np.array([np.load(pose_file) for pose_file in self.pose_files]).reshape(-1, 4, 4)

    def compute_rel_trafo(self, i: int, j: int, ) -> np.ndarray:
        """
        Get the relative pose between two keyframes.
        """
        return np.linalg.inv(self.pose_matrix[i]) @ self.pose_matrix[j]
    
    def compute_rel_trafo_scene(self, i: int, j: int, scene_idx: int) -> np.ndarray:
        """
        Get the relative pose between two keyframes.
        """
        return np.linalg.inv(self.pose_matrix[scene_idx][i])@ self.pose_matrix[scene_idx][j]


    def mask2orig(self, masked_idcs: Tuple[int, int] | int) -> Tuple[int, int] | int:
        """
        Convert masked indices to original indices.
        
        Args:
            masked_idcs (Tuple[int, int] | int): The masked indices to convert.
        Returns:
            _ (Tuple[int, int] | int): The original indices.
        """
        if isinstance(masked_idcs, int):
            return self.mask_to_orig[masked_idcs]
        elif isinstance(masked_idcs, tuple):
            return self.mask_to_orig[masked_idcs[0]], self.mask_to_orig[masked_idcs[1]]
        else:
            raise ValueError("Input must be either an integer or a tuple of integers.")
        
    def add_global_descriptors(self, global_descriptors: torch.Tensor | None, save_path: str = None) -> None:
        expected = self.num_keyframes
        assert global_descriptors.shape[0] == expected, "Number of global descriptors does not match number of keyframes."
        self.global_desc = global_descriptors
        if save_path is not None:
            # np.save(save_path, global_descriptors.cpu().numpy())
            torch.save(global_descriptors.cpu(), save_path)

    def load_global_descriptors(self, path: str) -> None:
        """
        Load the global descriptors from disk.
        """
        assert path is not None, "Path to global descriptors must be given."
        self.global_desc = torch.load(path, weights_only=True)


if __name__ == "__main__":
    #folder = "/home/wxm/Loopgnn/data/td2/train/"
    #folder = "/home/wxm/Loopgnn/data/RUT_RT/train/"
    folder = "/home/wxm/Loopgnn2/data/HAUD1/train/"
    print("folder:", folder)
    seqs = [d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d))]
    print("seqs:", seqs)
    for seq in seqs:
        img_files = glob.glob(os.path.join(folder, seq, "*_cam0.png"))
        gt_files = glob.glob(os.path.join(folder, seq, "*_gt_pose.npy"))
        abs_gt_files = glob.glob(os.path.join(folder, seq, "*_gt_abs_pose.npy"))
        print(f"{seq}: images={len(img_files)}, gt_pose={len(gt_files)}, abs_gt_pose={len(abs_gt_files)}")
        for f in img_files:
            print("  image:", f)
        for f in gt_files:
            print("  gt_pose:", f)
        for f in abs_gt_files:
            print("  abs_gt_pose:", f)
    track = TD2Keyframes(folder, mode="multi", seqs=seqs)
