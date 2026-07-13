import numpy as np
import torch
import torch.utils.data
import cv2
import os.path as osp
from glob import glob
from config import cfg
from utils.sam import sam_3d
from utils.preprocessing import load_img


class AnimatableHuman(torch.utils.data.Dataset):
    """
    Dataset loader for AnimatableHuman format.

    Expected layout under cfg.data_dir/cfg.subject_id:
      - img/frame_XXXXXX.jpg (or .png)
      - mask/frame_XXXXXX.png
      - mhr_results.pth
    """

    def __init__(self, transform, data_split):
        self.data_split = data_split
        self.transform = transform
        self.root_path = osp.join(cfg.data_dir, cfg.subject_id)
        (self.cam_params, self.img_paths, self.mask_paths, self.bboxes,
         self.sam3d_params, self.scene, self.frame_idx_list) = self.load_data()
        self.load_id_info()
        self.cam_dist = self.get_cam_dist()

    def _resolve_img_path(self, frame_name):
        img_dir = osp.join(self.root_path, 'img')
        img_path = osp.join(img_dir, frame_name)
        if osp.exists(img_path):
            return img_path
        base_name = osp.splitext(frame_name)[0]
        candidates = sorted(glob(osp.join(img_dir, base_name + '.*')))
        return candidates[0] if candidates else img_path

    def _bbox_xyxy_to_xywh(self, bbox, img_width, img_height):
        bbox = np.asarray(bbox, dtype=np.float32).reshape(-1)
        if bbox.size < 4:
            return np.array([0.0, 0.0, float(img_width), float(img_height)], dtype=np.float32)
        x1, y1, x2, y2 = bbox[:4]
        w = x2 - x1
        h = y2 - y1
        if w <= 0 or h <= 0:
            return np.array([x1, y1, max(0.0, x2), max(0.0, y2)], dtype=np.float32)
        return np.array([x1, y1, w, h], dtype=np.float32)

    def _make_dummy_scene(self):
        # Minimal scene point cloud to satisfy Gaussian initialization.
        return torch.FloatTensor([
            [-0.5, -0.5, 0.0, 0.5, 0.5, 0.5],
            [0.5, -0.5, 0.0, 0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.0, 0.5, 0.5, 0.5],
            [0.5, 0.5, 0.0, 0.5, 0.5, 0.5],
        ])

    def load_data(self):
        mhr_results_path = osp.join(self.root_path, 'mhr_results.pth')
        print(f"Loading MHR results from {mhr_results_path}")
        data = torch.load(mhr_results_path, map_location='cpu', weights_only=False)
        results_dict = data.get('results', {})

        img_dir = osp.join(self.root_path, 'img')
        img_list = sorted(glob(osp.join(img_dir, '*.jpg'))) + sorted(glob(osp.join(img_dir, '*.png')))
        if not img_list:
            raise FileNotFoundError(f"No images found in {img_dir}")
        sample_img = cv2.imread(img_list[0])
        if sample_img is None:
            raise IOError(f"Failed to read sample image {img_list[0]}")
        img_height, img_width = sample_img.shape[:2]

        cam_params = {}
        img_paths = {}
        mask_paths = {}
        bboxes = {}
        sam3d_params = {}
        frame_idx_list = []

        def to_numpy(val):
            if isinstance(val, torch.Tensor):
                return val.cpu().numpy().astype(np.float32)
            return np.asarray(val, dtype=np.float32)

        for frame_name, frame_data in results_dict.items():
            if frame_name in ['metadata', 'failed_images']:
                continue
            base_name = osp.splitext(frame_name)[0]
            try:
                frame_idx = int(base_name.replace('frame_', ''))
            except ValueError:
                continue

            person_results = frame_data.get('results', [])
            if not person_results:
                continue
            person_result = person_results[0]

            pred_cam_t = to_numpy(person_result['pred_cam_t']).reshape(-1)
            focal_length = float(person_result['focal_length'])

            R = np.eye(3, dtype=np.float32)
            t = -pred_cam_t
            focal = np.array([focal_length, focal_length], dtype=np.float32)
            princpt = np.array([img_width / 2.0, img_height / 2.0], dtype=np.float32)

            cam_params[frame_idx] = {
                'R': R,
                't': t,
                'focal': focal,
                'princpt': princpt,
            }

            img_paths[frame_idx] = self._resolve_img_path(frame_name)
            mask_paths[frame_idx] = osp.join(self.root_path, 'mask', base_name + '.png')

            bbox = to_numpy(person_result.get('bbox', [0, 0, img_width, img_height])).reshape(-1)
            bboxes[frame_idx] = self._bbox_xyxy_to_xywh(bbox, img_width, img_height)

            sam3d_output = {
                'mhr_model_params': to_numpy(person_result['mhr_model_params']),
                'shape_params': to_numpy(person_result['shape_params']),
                'expr_params': to_numpy(person_result['expr_params']),
                'pred_cam_t': to_numpy(person_result['pred_cam_t']),
            }

            if person_result.get('global_rot') is not None:
                sam3d_output['global_rot'] = to_numpy(person_result['global_rot'])
            if person_result.get('pred_keypoints_3d') is not None:
                sam3d_output['pred_keypoints_3d'] = to_numpy(person_result['pred_keypoints_3d'])
            if person_result.get('pred_joint_coords') is not None:
                sam3d_output['pred_joint_coords'] = to_numpy(person_result['pred_joint_coords'])

            sam3d_params[frame_idx] = sam3d_output
            frame_idx_list.append(frame_idx)

        frame_idx_list = sorted(frame_idx_list)

        for frame_idx in sam3d_params:
            for key, value in sam3d_params[frame_idx].items():
                if isinstance(value, np.ndarray):
                    sam3d_params[frame_idx][key] = np.ascontiguousarray(value)

        print(f"Loaded {len(frame_idx_list)} frames")

        shape_params_list = [sam3d_params[idx]['shape_params'] for idx in frame_idx_list if 'shape_params' in sam3d_params[idx]]
        if shape_params_list:
            avg_shape_param = np.mean(shape_params_list, axis=0)
            self.avg_shape_param = torch.FloatTensor(avg_shape_param)
            print(f"Calculated avg_shape_param from {len(shape_params_list)} frames")
        else:
            self.avg_shape_param = None

        if self.data_split == 'train':
            frame_idx_list = frame_idx_list * 100

        scene = self._make_dummy_scene()
        return cam_params, img_paths, mask_paths, bboxes, sam3d_params, scene, frame_idx_list

    def load_id_info(self):
        if sam_3d is not None and sam_3d.vertex_num is None:
            sam_3d.vertex_num = 10475

    def get_cam_dist(self):
        cam_pos_list = np.stack([-cam['t'] for cam in self.cam_params.values()])
        cam_pos_mean = np.mean(cam_pos_list, axis=0)
        dist_max = np.max(np.sqrt(np.sum((cam_pos_list - cam_pos_mean) ** 2, axis=1)))
        translate = torch.from_numpy(-cam_pos_mean).float()
        radius = torch.tensor([max(dist_max * 1.1, 1.0)]).float()
        return {'translate': translate, 'radius': radius}

    def __len__(self):
        return len(self.frame_idx_list)

    def __getitem__(self, idx):
        frame_idx = self.frame_idx_list[idx]

        img = load_img(self.img_paths[frame_idx])
        img = self.transform(img.astype(np.float32)) / 255.0

        mask = cv2.imread(self.mask_paths[frame_idx])[:, :, 0, None] / 255.0
        mask = self.transform((mask > 0.5).astype(np.float32))

        bbox = self.bboxes[frame_idx]

        data = {
            'img': img,
            'mask': mask,
            'bbox': bbox,
            'cam_param': self.cam_params[frame_idx],
            'frame_idx': frame_idx,
        }
        return data
