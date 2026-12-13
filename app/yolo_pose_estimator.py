#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from ultralytics import YOLO
import numpy as np

class YOLOPoseEstimator:
    """
    使用 YOLOv8-pose 进行人体姿态估计，输出 COCO 17 点格式。
    与原有 ErgoEvaluator 接口完全兼容。
    """
    def __init__(self, model_size='l', device='cuda', model_path=None):
        """
        :param model_size: 'n', 's', 'm', 'l' —— YOLOv8-pose 模型大小
        :param device: 'cuda' or 'cpu'
        """
        model_map = {
            'n': 'yolov8n-pose.pt',
            's': 'yolov8s-pose.pt',
            'm': 'yolov8m-pose.pt',
            'l': 'yolov8l-pose.pt'
        }
        model_name = model_path or model_map.get(model_size, 'yolov8s-pose.pt')
        print(f"📦 加载 YOLOv8-pose 模型: {model_name} on {device}")
        self.model = YOLO(model_name)
        self.device = device
        self.keypoint_threshold = 0.3  # 可调：关键点置信度阈值

    def predict(self, image_path):
        """
        :param image_path: 输入图像路径
        :return: 长度为 17 的列表，格式 [None, ..., (x, y), ...]，对应 COCO 17 点
                 索引: 0=nose, 5=L shoulder, 6=R shoulder, ..., 16=R ankle
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"图像未找到: {image_path}")

        # 推理
        results = self.model(image_path, device=self.device, verbose=False)

        if not results or len(results[0].keypoints) == 0:
            return [None] * 17

        # 获取所有检测到的人
        keypoints_xy = results[0].keypoints.xy.cpu().numpy()      # shape: (N, 17, 2)
        confidences = results[0].keypoints.conf.cpu().numpy()     # shape: (N, 17)
        boxes = results[0].boxes.xywh.cpu().numpy()               # shape: (N, 4) [x, y, w, h]

        if len(keypoints_xy) == 0:
            return [None] * 17

        # 选择面积最大的人体（最显著的工人）
        areas = boxes[:, 2] * boxes[:, 3]  # w * h
        main_person_idx = np.argmax(areas)
        
        kpts = keypoints_xy[main_person_idx]      # (17, 2)
        confs = confidences[main_person_idx]      # (17,)

        # 构建 COCO 17 点列表
        coco_kps = []
        for i in range(17):
            if confs[i] > self.keypoint_threshold and np.isfinite(kpts[i]).all():
                x, y = map(float, kpts[i])
                coco_kps.append((x, y))
            else:
                coco_kps.append(None)
        return coco_kps
