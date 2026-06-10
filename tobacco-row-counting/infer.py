# -*- coding: utf-8 -*-
"""
infer_pixel_metrics.py

使推理阶段的评估指标与训练/验证阶段完全一致（pixel-only 口径）：

- 像素级：precision / recall / f1 / accuracy / iou / dice / val_loss
- 行长：MAElen / MRElen / ACClen
- 不包含线段数（segments/line_count）相关指标

实现方式：
- 复用 utils.validation_utils.py 中的 eval_net / save_single_subimage / get_next_run_number 等逻辑
- 推理时从 session yaml 的 checkpoint.gt_cache_json 读取 GT 折线长度缓存，并传入 eval_net(..., gt_cache=...)

注意：
- 你必须先用“Labelme linestrip 计算 GT polyline 长度”的脚本生成 gt_cache_json（键为 tile name 的 stem）
"""

import argparse
import os
import random
import platform
import numpy as np

import torch
from torch import nn

import utils.utils as utils
from dataset.learning_dataset_originle import dataset_loader
from networks.orthoseg import OrthoSeg
from utils import tf_writer

# 关键：复用验证代码（确保推理指标与验证一致）
from utils.validation_utils import (
    eval_net,
    save_single_subimage,
    get_next_run_number,
)


def set_global_seed(seed: int = 42, deterministic: bool = True):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")


def network_wrapper(session_settings, model=None, pretrained_file=None):
    network_param = session_settings['network']
    if model is not None:
        network_param['model'] = model

    image_shape = network_param['input_shape']
    bands = network_param['bands']
    pretrained_path = network_param['pretrained']['path']
    pretrained_flag = network_param['pretrained']['use']

    count = 0
    for _, v in bands.items():
        if v is True:
            count += 1

    model = OrthoSeg(network_param, image_shape, channels=count)

    if pretrained_file is None:
        pretrained_file = network_param['pretrained']['file']
        if pretrained_flag is True:
            pretrained_to_load = os.path.join(pretrained_path, pretrained_file + '.pth')
            if os.path.isfile(pretrained_to_load):
                print("[INF] Loading Pretrained model: " + pretrained_to_load)
                model.load_state_dict(torch.load(pretrained_to_load))
            else:
                print("[INF] No pretrained weights loaded: " + pretrained_to_load)
    else:
        pretrained_to_load = pretrained_file + '.pth'
        if os.path.isfile(pretrained_to_load):
            model.load_state_dict(torch.load(pretrained_to_load))
            print("[INF] Loaded Pretrained model: " + pretrained_to_load)
        else:
            print("[INF] No pretrained weights loaded: " + pretrained_to_load)

    if not os.path.isdir(pretrained_path):
        os.makedirs(pretrained_path)

    device = 'cpu'
    if torch.cuda.is_available():
        device = 'cuda:0'
        torch.cuda.empty_cache()

    model.to(device)
    model.eval()
    return model, pretrained_path, device


def dataset_loader_wrapper(root, session_settings):
    pc_name = platform.node()
    print("[INFO]: " + pc_name)

    dataset_cfg = session_settings['dataset']
    sensor = dataset_cfg['name']
    param = dataset_cfg['loader']

    shuffle = param['shuffle']
    batch_size = param['batch_size']
    workers = param['workers']

    bands = session_settings['network']['bands']
    agro_index = session_settings['network']['index']

    testset = dataset_cfg['test']
    augment = dataset_cfg['augment']

    ds = dataset_loader(
        root=root,
        sensor=sensor,
        bands=bands,
        agro_index=agro_index,
        augment=augment,
        trainset=[],
        testset=testset,
        batch_size=batch_size,
        shuffle=shuffle,
        workers=workers
    )
    return ds.get_test_loader()


def main():
    parser = argparse.ArgumentParser("./infer_pixel_metrics.py")

    parser.add_argument('--data_root', '-r', type=str, default='dataset\\learning')
    parser.add_argument('--model', '-m', type=str, default='unet_bn')
    parser.add_argument('--session', '-f', type=str, default='dev')
    parser.add_argument('--pretrained', '-p', type=str,
                        default=r"checkpoints\unet_bn\finaleecheckpoints\checkpoints_aug_self100_row1\823unett1_f1_bce_weighted3_mask15\ms\\rgb_segnet_best")
    parser.add_argument('--writer', type=str, default='hd_segnet')
    parser.add_argument('--save_preds', type=int, default=1, help="Whether to save predicted masks (1=yes,0=no)")
    parser.add_argument('--save_dir', type=str, default="", help="Optional: override save directory under single_subimage_predictions")

    FLAGS, _ = parser.parse_known_args()

    set_global_seed(42)

    session = FLAGS.session
    model_name = FLAGS.model
    root = FLAGS.data_root
    writer_name = FLAGS.writer

    pretrained = None if FLAGS.pretrained == "" else FLAGS.pretrained

    session_file = os.path.join('session', session + '.yaml')
    if not os.path.isfile(session_file):
        print("[ERR] Session file does not exist: " + session_file)
        raise NameError(session_file)

    session_settings = utils.load_config(session_file)

    # 关键：推理使用与验证一致的 GT polyline 缓存
    gt_cache_json = session_settings.get("checkpoint", {}).get("gt_cache_json", None)
    if not gt_cache_json:
        raise ValueError(
            "缺少 checkpoint.gt_cache_json。推理阶段要与验证一致（GTpolyline），必须配置为 "
            "由 Labelme linestrip 计算得到的 gt_line_metrics_polyline.json。"
        )

    network, pretrained_path, device = network_wrapper(
        session_settings, model=model_name, pretrained_file=pretrained
    )
    test_loader = dataset_loader_wrapper(root, session_settings)
    criterion = nn.BCEWithLogitsLoss()

    writer_path = os.path.join('saved', session_settings.get('run', 'run'), writer_name)
    writer = tf_writer.writer(writer_path, mode=['train', 'val'])

    metrics, prediction_masks, dataset_name = eval_net(
        network, test_loader, device, criterion, writer, epoch=0,
        save_flag=False
    )

    print("[INF] Final metrics (aligned with validation):")
    keys = ['val_loss', 'f1', 'iou', 'precision', 'recall', 'dice', 'accuracy']
    for k in keys:
        if k in metrics:
            print(f"  {k}: {metrics[k]}")
    print(f"[INF] Dataset name: {dataset_name}")

    if int(FLAGS.save_preds) == 1:
        base_save_dir = "finalpredictions"
        if FLAGS.save_dir.strip():
            save_dir = FLAGS.save_dir
        else:
            run_number = get_next_run_number(base_save_dir)
            save_dir = os.path.join(base_save_dir, f'unet_bn_trainS3testS2resam{run_number}')

        for pred_dict in prediction_masks:
            save_single_subimage(pred_dict, save_dir)

        print(f"[INF] 预测掩码已保存至: {os.path.abspath(save_dir)}")


if __name__ == '__main__':
    main()
