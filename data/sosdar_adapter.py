import mmcv
import numpy as np
import os
import cv2
import torch
import open3d as o3d
import json
import time
import sys
from mmdet.datasets import DATASETS, PIPELINES
from mmdet3d.datasets import Custom3DDataset
from mmdet3d.core.bbox import LiDARInstance3DBoxes
from mmdet3d.core.points import LiDARPoints # [新增导入]

# ====================================================================
# [1] 工具函数
# ====================================================================
def parse_osdar23_calibration(calib_file, target_camera='rgb_center'):
    if not os.path.exists(calib_file):
        return np.eye(4)
    with open(calib_file, 'r') as f:
        lines = f.readlines()
    intrinsics = np.eye(3)
    extrinsics = np.eye(4)
    found_sensor = False
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        idx += 1
        if line.startswith("data_folder:"):
            folder_name = line.split(":")[1].strip()
            found_sensor = (folder_name == target_camera)
        if found_sensor:
            if line.startswith("camera_matrix:"):
                matrix_str = line.split("[")[1]
                while "]" not in matrix_str:
                    matrix_str += lines[idx].strip()
                    idx += 1
                matrix_str = matrix_str.replace(']', '').replace(';', ',')
                values = [float(x) for x in matrix_str.split(',') if x.strip()]
                if len(values) == 9: intrinsics = np.array(values).reshape(3, 3)
            if line.startswith("combined homogenous transform:"):
                matrix_str = ""
                while "]" not in matrix_str:
                    matrix_str += lines[idx].strip()
                    idx += 1
                if "[" in matrix_str: matrix_str = matrix_str.split("[")[1]
                matrix_str = matrix_str.replace(']', '').replace(';', ',')
                values = [float(x) for x in matrix_str.split(',') if x.strip()]
                if len(values) == 16: extrinsics = np.array(values).reshape(4, 4)
                break
    view_pad = np.eye(4)
    view_pad[:3, :3] = intrinsics
    lidar2img = view_pad @ extrinsics
    return lidar2img

# ====================================================================
# [2] Pipeline
# ====================================================================
@PIPELINES.register_module()
class LoadSOSDaRPCD(object):
    def __init__(self, load_dim=4, use_dim=4):
        self.load_dim = load_dim
        self.use_dim = use_dim

    def __call__(self, results):
        filename = results['pts_filename']
        try:
            pcd = o3d.io.read_point_cloud(filename)
            points = np.asarray(pcd.points)
            
            # 补齐强度维度
            if points.shape[1] == 3:
                points = np.hstack([points, np.zeros((points.shape[0], 1))])
                
            points = points.astype(np.float32)
            
            # [关键修复] 包装成 LiDARPoints
            points = LiDARPoints(
                points, 
                points_dim=points.shape[-1], 
                attribute_dims=None
            )
            
            results['points'] = points
            results['pts_fields'] = ['x', 'y', 'z', 'intensity'][:self.use_dim]
            
        except Exception as e:
            # print(f"❌ [Pipeline Error] Load PCD failed: {filename} ({e})", flush=True)
            # 兜底
            points = LiDARPoints(
                np.zeros((1, self.use_dim), dtype=np.float32),
                points_dim=self.use_dim
            )
            results['points'] = points
            
        return results

@PIPELINES.register_module()
class FormatPoly(object):
    def __call__(self, results):
        if 'gt_poly_3d' in results:
            poly = results['gt_poly_3d']
            if len(poly) == 0:
                results['gt_poly_3d'] = torch.zeros((0, 3), dtype=torch.float32)
            else:
                results['gt_poly_3d'] = [torch.from_numpy(p).float() if isinstance(p, np.ndarray) else p for p in poly]
        return results

# ====================================================================
# [3] Dataset 主类
# ====================================================================
@DATASETS.register_module()
class SOSDaRDataset(Custom3DDataset):
    CLASSES = ('car', 'pedestrian', 'obstacle')
    JSON_CACHE = {} 

    def __init__(self, data_root, ann_file, pipeline=None, classes=None, modality=None, box_type_3d='LiDAR', filter_empty_gt=True, test_mode=False):
        print(f"🔍 [Init] SOSDaRDataset initializing...", flush=True)
        # 强制关闭过滤，防止死循环
        filter_empty_gt = False 
        super().__init__(data_root=data_root, ann_file=ann_file, pipeline=pipeline, classes=classes, modality=modality, box_type_3d=box_type_3d, filter_empty_gt=filter_empty_gt, test_mode=test_mode)
        print(f"✅ [Init] Done. Size: {len(self.data_infos)}", flush=True)
        self.counter = 0

    def prepare_train_data(self, index):
        self.counter += 1
        # 心跳打印
        if self.counter < 5 or self.counter % 100 == 0:
            print(f"⚡ Processing frame {index} (Total: {self.counter})...", flush=True)

        input_dict = self.get_data_info(index)
        if input_dict is None:
            return None
            
        self.pre_pipeline(input_dict)
        example = self.pipeline(input_dict)
        return example

    def get_data_info(self, index):
        info = self.data_infos[index]
        
        # 如果没有图像，跳过 (防止崩)
        if not info.get('img_path'):
            return None

        input_dict = dict(
            pts_filename=info['lidar_path'],
            sample_idx=info['sample_idx'],
            img_prefix=None,
            img_info=dict(filename=info['img_path'])
        )

        target_cam = 'rgb_center'
        if 'rgb_highres_center' in info['img_path']:
            target_cam = 'rgb_highres_center'
            
        if info.get('calib_path'):
            input_dict['lidar2img'] = parse_osdar23_calibration(info['calib_path'], target_cam)
        else:
            input_dict['lidar2img'] = np.eye(4)
        
        if not self.test_mode:
            annos = self.get_ann_info(index)
            input_dict['ann_info'] = annos
            if annos:
                input_dict['gt_bboxes_3d'] = annos['gt_bboxes_3d']
                input_dict['gt_labels_3d'] = annos['gt_labels_3d']
                input_dict['gt_poly_3d'] = annos.get('gt_poly_3d', [])
        return input_dict

    def get_ann_info(self, index):
        info = self.data_infos[index]
        gt_bboxes_3d = []
        gt_labels_3d = []
        gt_poly_3d = [] 
        
        try:
            lidar_path = info['lidar_path']
            scene_dir = os.path.dirname(os.path.dirname(lidar_path))
            
            if scene_dir not in self.JSON_CACHE:
                try:
                    json_files = [f for f in os.listdir(scene_dir) if f.endswith('_labels.json')]
                    if json_files:
                        with open(os.path.join(scene_dir, json_files[0]), 'r') as f:
                            self.JSON_CACHE[scene_dir] = json.load(f)
                    else:
                        self.JSON_CACHE[scene_dir] = None
                except:
                    self.JSON_CACHE[scene_dir] = None

            data = self.JSON_CACHE.get(scene_dir)
            if data:
                fid = str(info['sample_idx'])
                frames = data.get('openlabel', {}).get('frames', {})
                frame_data = frames.get(fid) or frames.get(int(fid))
                
                if frame_data:
                    objects = frame_data.get('objects', {})
                    for obj_id, obj_info in objects.items():
                        obj_data = obj_info.get('object_data', {})
                        cuboid = obj_data.get('cuboid', {})
                        val = None
                        if isinstance(cuboid, list):
                            if len(cuboid) > 0:
                                if isinstance(cuboid[0], dict): val = cuboid[0].get('val')
                                elif isinstance(cuboid[0], (int, float)): val = cuboid
                        elif isinstance(cuboid, dict):
                            val = cuboid.get('val')
                        
                        if val and len(val) == 10:
                            x, y, z = val[0], val[1], val[2]
                            l, w, h = val[7], val[8], val[9]
                            
                            # [坐标打印] 前5个打印出来看看
                            if self.counter < 5:
                                print(f"📍 [DEBUG] Obj: x={x:.1f}, y={y:.1f}, z={z:.1f}", flush=True)

                            qx, qy, qz, qw = val[3], val[4], val[5], val[6]
                            import math
                            siny_cosp = 2 * (qw * qz + qx * qy)
                            cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
                            yaw = math.atan2(siny_cosp, cosy_cosp)
                            
                            otype = obj_info.get('type', '').lower()
                            label_idx = -1
                            if 'rail' in otype or 'train' in otype or 'wagon' in otype: label_idx = 0 
                            elif 'person' in otype or 'human' in otype: label_idx = 1
                            elif 'obstacle' in otype or 'catenary' in otype: label_idx = 2
                            
                            if label_idx >= 0:
                                gt_bboxes_3d.append([x, y, z, l, w, h, yaw])
                                gt_labels_3d.append(label_idx)

        except Exception:
            pass

        if gt_bboxes_3d:
            gt_bboxes_3d = np.array(gt_bboxes_3d, dtype=np.float32)
            gt_labels_3d = np.array(gt_labels_3d, dtype=np.long)
        else:
            gt_bboxes_3d = np.zeros((0, 7), dtype=np.float32)
            gt_labels_3d = np.zeros((0,), dtype=np.long)

        ann_info = dict(
            gt_bboxes_3d=LiDARInstance3DBoxes(gt_bboxes_3d, box_dim=7, origin=(0.5, 0.5, 0.5)),
            gt_labels_3d=gt_labels_3d,
            gt_poly_3d=gt_poly_3d
        )
        return ann_info