#!/usr/bin/env python3
# This file is covered by the LICENSE file in the root of this project.

import argparse
import subprocess
import datetime
from shutil import copyfile
import os
import shutil
import tqdm
# rom sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import signal, sys
import numpy as np

import cv2
import torch.nn.functional as F

# Optional: skeletonization backend
try:
    from skimage.morphology import skeletonize as _sk_skeletonize
except Exception:
    _sk_skeletonize = None

from torch.utils import tensorboard
from PIL import Image
from utils import tf_writer
from utils import segment_metrics as seg_metrics

np.seterr(divide='ignore', invalid='ignore')

import utils.utils as utils
from dataset.learning_dataset_originle import dataset_loader

from datetime import datetime
import random

import torch
from torch import optim
from torch import nn
from networks.orthoseg import OrthoSeg
from utils.saver import saver
from utils import loss_functions

from utils.validation_utils import eval_net, logit2label, evaluation, save_single_subimage, get_next_run_number
import platform

LOSS_WEIGHTS = {'RGBX7': 4.9, 'Multispectral': 5.05}


def set_global_seed(seed: int = 42, deterministic: bool = True):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 让 PyTorch 尽量使用确定性实现
    if deterministic:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        # 对某些 cuBLAS 路径需要（CUDA>=10.2）
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")  # 或 ":4096:8"


def network_wrapper(session_settings, pretrained_file=None):
    network_param = session_settings['network']
    image_shape = network_param['input_shape']
    bands = network_param['bands']
    index = network_param['index']
    pretrained_path = network_param['pretrained']['path']
    pretrained_flag = network_param['pretrained']['use']
    drop_rate = network_param['drop_rate']
    model_name = network_param['model']

    # Dump to terminal
    print("-" * 100)
    print("[Network] ")
    for key, value in network_param.items():
        print("{}: {} ".format(key, value))
    print("-" * 100)
    if pretrained_file == None:
        pretrained_file = network_param['pretrained']['file']

    count = 0
    for key, value in bands.items():
        if value == True:
            count = count + 1

    model = OrthoSeg(network_param, image_shape, channels=count, drop_rate=drop_rate)
    root = os.path.join('checkpoints', model_name, pretrained_path)

    if pretrained_flag == True:

        pretrained_to_load = os.path.join(root, pretrained_file + '.pth')
        if os.path.isfile(pretrained_to_load):
            print("[INF] Loading Pretrained model: " + pretrained_to_load)
            model.load_state_dict(torch.load(pretrained_to_load))
        else:
            print("[INF] No pretrained weights loaded: " + pretrained_to_load)

        if not os.path.isdir(root):
            os.makedirs(root)

    # Device configuration
    device = 'cpu'
    if torch.cuda.is_available():
        device = 'cuda:0'
        device = session_settings['device']
        torch.cuda.empty_cache()

    model.to(device)
    model.train()
    return (model, root, device)


# ==================================================

def dataset_loader_wrapper(root, session_settings, savage_mode):
    """
    dataset parser

    Input:
     - session_settings: file name to settings
    Output:
     - testloader
     - trainloader

    """
    pc_name = platform.node()
    print("[INFO]: " + pc_name)
    dataset = session_settings['dataset']
    # root =  dataset['root']
    sensor = dataset['name']
    param = dataset['loader']

    if 'fraction' in dataset:
        fraction = dataset['fraction']
    else:
        fraction = None

    shuffle = param['shuffle']
    batch_size = param['batch_size']
    workers = param['workers']

    bands = session_settings['network']['bands']
    agro_index = session_settings['network']['index']

    trainset = dataset['train']
    testset = dataset['test']

    augment = dataset['augment']

    dataset = dataset_loader(root=root,  # path to dataset
                             sensor=sensor,  # [Multispectral,RGBX7]
                             bands=bands,  # [R,G,B,NIR,RE,Thermal]
                             agro_index=agro_index,  # [NDVI]
                             augment=augment,  # [True, False]
                             trainset=trainset,  # [esac1,esca2,valdoeiro]
                             testset=testset,  # [esac1,esca2,valdoeiro]
                             batch_size=batch_size,
                             shuffle=shuffle,
                             workers=workers,
                             fraction={'train': fraction, 'test': fraction},  # [0,1]
                             savage_mode=savage_mode
                             )

    # Get loaders
    testloader = dataset.get_test_loader()
    trainloader = dataset.get_train_loader()

    return (trainloader, testloader)


# ==================================================

def load_optimizer_wrapper(model, session_settings):
    """
    加载优化器
    :param model: 模型
    :param session_settings: 会话设置
    :return: 优化器
    """
    param = session_settings['optimizer']

    lr = param['lr']
    w_decay = param['w_decay']
    amsgrad = param['amsgrad']
    epsilon = param['epsilon_w']
    betas = tuple(param['betas'])

    optimizer = optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=w_decay,
        # eps = epsilon,
        amsgrad=amsgrad,
        # betas = betas,
    )

    return optimizer


def get_optimizer_and_loss(model, session_settings, device):
    """
    获取优化器和损失函数
    :param model: 模型
    :param session_settings: 会话设置
    :param device: 计算设备
    :return: 优化器和损失函数
    """
    # 获取优化器
    optimizer = load_optimizer_wrapper(model, session_settings)

    # 获取损失函数配置
    loss_config = session_settings.get('loss', {})

    # 使用外部模块获取损失函数
    criterion = loss_functions.get_loss_function(loss_config, device)

    return optimizer, criterion


# =============================================================================



def _to_u8_gray(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return (x * 255).astype(np.uint8)


def _tensor_img_to_u8_rgb(img_t: torch.Tensor) -> np.ndarray:
    if img_t.ndim == 4:
        img_t = img_t[0]
    img = img_t.detach().float().cpu().numpy()  # (C,H,W)
    C, H, W = img.shape
    if C >= 3:
        rgb = img[:3]
    else:
        rgb = np.repeat(img[:1], 3, axis=0)

    vmin = np.percentile(rgb, 1)
    vmax = np.percentile(rgb, 99)
    rgb = (rgb - vmin) / (vmax - vmin + 1e-6)
    rgb = np.clip(rgb, 0, 1)
    rgb = np.transpose(rgb, (1, 2, 0))
    return (rgb * 255).astype(np.uint8)


def save_endzone_debug(
        save_dir: str,
        img: torch.Tensor,
        gt_mask: torch.Tensor,
        end_zone: torch.Tensor,
        logits: torch.Tensor,
        thres: float = 0.5,
        max_items: int = 2
):
    os.makedirs(save_dir, exist_ok=True)

    probs = torch.sigmoid(logits).detach()
    pred_bin = (probs > thres).float()

    B = gt_mask.shape[0]
    n_save = min(B, max_items)

    for b in range(n_save):
        rgb = _tensor_img_to_u8_rgb(img[b:b + 1])

        gt = gt_mask[b, 0].detach().float().cpu().numpy()
        ez = end_zone[b, 0].detach().float().cpu().numpy()
        pr = probs[b, 0].detach().float().cpu().numpy()
        pb = pred_bin[b, 0].detach().float().cpu().numpy()

        gt_u8 = _to_u8_gray(gt)
        ez_u8 = _to_u8_gray(ez)
        pr_u8 = _to_u8_gray(pr)
        pb_u8 = _to_u8_gray(pb)

        overlay = rgb.copy()
        # RGB overlay: GT green, end_zone red, pred blue
        overlay[gt_u8 > 0, 1] = 255
        overlay[ez_u8 > 0, 0] = 255
        overlay[pb_u8 > 0, 2] = 255

        prefix = f"b{b:02d}"
        cv2.imwrite(os.path.join(save_dir, f"{prefix}_rgb.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(os.path.join(save_dir, f"{prefix}_gt.png"), gt_u8)
        cv2.imwrite(os.path.join(save_dir, f"{prefix}_end_zone.png"), ez_u8)
        cv2.imwrite(os.path.join(save_dir, f"{prefix}_pred_prob.png"), pr_u8)
        cv2.imwrite(os.path.join(save_dir, f"{prefix}_pred_bin.png"), pb_u8)
        cv2.imwrite(os.path.join(save_dir, f"{prefix}_overlay.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


if __name__ == '__main__':
    parser = argparse.ArgumentParser("./infer.py")

    parser.add_argument(
        '--data_root', '-r',
        type=str,
        required=False,
        # default='/home/tiago/learning',
        #default='C:\\Users\\GIV\\Project\\myproject\\DL_vineyard_segmentation_study-main\dataset\learning',
        default='dataset\learning',
       #default='/home/lsl/myproject2/DL_vineyard_segmentation_study-main/dataset/learning',
        help='Directory to get the trained model.'
    )

    parser.add_argument(
        '--model', '-m',
        type=str,
        required=False,
        default='segnet',
        help='Directory to get the trained model.'
    )

    parser.add_argument(
        '--session', '-f',
        type=str,
        required=False,
        # default='hd/rgb',
        default='ms/rgb',
        # default='dev',
        help='Directory to get the trained model.'
    )

    parser.add_argument(
        '--pretrained', '-p',
        type=str,
        required=False,
        # default="checkpoints1\\t1\ms\\rgb_segnet_best",
        default="checkpoints\segnet\checkpoints_nir_self30\\rgb_re_nir_segnet_best",
        help='Directory to get the trained model.'
    )

    parser.add_argument(
        '--plot',
        type=int,
        required=False,
        default=1,
        help='Directory to get the trained model.'
    )

    parser.add_argument(
        '--writer',
        type=str,
        required=False,
        default='aug\\color_space\\soft_aug\\full\\segnet\\originle',
        help='Directory to get the trained model.'
    )

    parser.add_argument(
        '--results',
        type=str,
        required=False,
        default='session_results.txt',
        help='Directory to get the trained model.'
    )

    FLAGS, unparsed = parser.parse_known_args()

    # print summary of what we will do
    print("----------")
    print("INTERFACE:")
    print("Plot flag: ", FLAGS.plot)
    print("----------\n")

    plot_flag = FLAGS.plot
    session = FLAGS.session
    root = FLAGS.data_root
    writer_name = FLAGS.writer

    set_global_seed(42)
    # 直接写正确的绝对路径（替换为你的项目根目录）
    #root_dir = "C:\\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main"
    #session_file = os.path.join(root_dir, 'session', session + '.yaml')  # 核心改动
    session_file = os.path.join('session', session + '.yaml')
    if not os.path.isfile(session_file):
        print("[ERR] Session file does not exist: " + session_file)
        raise NameError(session_file)
    # load session parameters
    session_settings = utils.load_config(session_file)
    set_global_seed(42)
    # Load network with specific parameters
    model, pretrained_path, device = network_wrapper(session_settings)
    # Load dataset
    # Get train and val loaders
    train_loader, val_loader = dataset_loader_wrapper(root, session_settings, savage_mode=0)
    # Set the loss function and optimizer
    optimizer, criterion = get_optimizer_and_loss(model, session_settings, device)

    # Saving settings
    saveing_param = session_settings['saver']
    saver_handler = saver(**session_settings['saver'])
    base_dir = os.path.join('saved', session_settings['run'], writer_name)
    run_id = datetime.now().strftime('%Y%m%d-%H%M%S')
    writer_path = os.path.join(base_dir, run_id)
    os.makedirs(writer_path, exist_ok=True)

    # os.makedirs('log')
    writer = tf_writer.writer(writer_path, mode=['train', 'val'])
    seg_scores = seg_metrics.compute_scores()
    epochs = session_settings['max_epochs']
    VAL_EPOCH = session_settings['report_val']

    session_name = session_settings['name']  # +':' + writer_name
    print("\n--------------------------------------------------------")
    print("[INF] Max Epochs: %d" % (epochs))
    print("[INF] Validation report epoch: %d" % (VAL_EPOCH))
    print("[INF] Loaded Model: " + session_settings['network']['model'])
    print("[INF] Device: " + device)
    print("[INF] Result File: " + saver_handler.get_result_file())
    print("[INF] Session: " + session_name)
    print("[INF] Writer: " + writer_name)
    print("--------------------------------------------------------\n")

    prediction_mask_bundle = []
    mask_to_disply = []
    indice_to_save = random.randint(0, epochs)

    # keeps the best values
    global_val_score = {
        'f1': -1, 'iou': -1, 'precision': -1, 'recall': -1,
        'dice': -1, 'accuracy': -1, 'val_loss': float('inf'),
        'train_loss': -1, 'epoch': 0, 'model': ''
    }
    try:
        for epoch in range(epochs):

            running_loss = 0
            loss_bag = np.array([])

            sub_epoch = epoch

            masks = []
            preds = []

            for i, batch in tqdm.tqdm(enumerate(train_loader)):
                model.train()

                img = batch['bands']
                mask = batch['mask']
                # print("batch images:", img.shape, img.dtype, img.min().item(), img.max().item())
                # print("batch masks:", mask.shape, mask.dtype, mask.min().item(), mask.max().item())

                img = img.to(device)
                mask = mask.to(device)

                optimizer.zero_grad()
                # compute output
                pred_mask = model(img)

                # --- Original segmentation loss ---
                loss_torch = criterion(pred_mask, mask)

                loss_torch.backward()
                optimizer.step()

                loss = loss_torch.detach().item()
                running_loss += loss
                if torch.isnan(loss_torch):
                    print("[WARN] WARNING NAN")

                bin_pred_mask = logit2label(pred_mask.detach(), thres=0.5, smooth_sigma=0)

                masks.append(mask.detach().cpu().numpy().flatten())
                preds.append(bin_pred_mask.flatten())
                # Plotting

            Y = np.concatenate(masks, axis=None)
            PREDS = np.concatenate(preds, axis=None)
            scores = evaluation(Y, PREDS)
            train_loss = running_loss / len(train_loader)

            # --- in train.py main loop, right after scores = evaluation(...) ---
            epoch_f1 = scores['f1']
            epoch_iou = scores['iou']
            epoch_prec = scores['precision']
            epoch_rec = scores['recall']
            epoch_dice = scores['dice']
            epoch_acc = scores['accuracy']

            # 保留你已有的可视化
            tb_frame = tf_writer.build_tb_frame(img, mask, bin_pred_mask)
            writer.add_image(tb_frame, epoch, 'train')
            writer.add_f1(epoch_f1, epoch, 'train')
            writer.add_loss(train_loss, epoch, 'train')
            writer._add_scalar('iou', epoch_iou, epoch, mode='train')
            writer._add_scalar('precision', epoch_prec, epoch, mode='train')
            writer._add_scalar('recall', epoch_rec, epoch, mode='train')
            writer._add_scalar('dice', epoch_dice, epoch, mode='train')
            writer._add_scalar('accuracy', epoch_acc, epoch, mode='train')

            print(f"[INF|Train] epoch: {epoch}/{epochs} | "
                  f"loss: {train_loss:.6f} | "
                  f"F1: {epoch_f1:.3f} | IoU: {epoch_iou:.3f} | "
                  f"P {epoch_prec:.3f} | R {epoch_rec:.3f} | "
                  f"Dice {epoch_dice:.3f} |  Acc {epoch_acc:.3f}")

            if epoch % VAL_EPOCH == 0:
                # Compute valuation
                #metric, prediction_masks, dataset_name = eval_net(model, val_loader, device, criterion, writer, epoch)
                metric, prediction_masks, dataset_name = eval_net(
                    model, val_loader, device, criterion, writer, epoch
                )

                print("[INF|Test] Mean Loss %0.2f Mean f1 %0.2f Mean IoU %0.2f" % (
                metric['val_loss'], metric['f1'], metric['iou']))

                #if metric['f1'] > global_val_score['f1']:
                    # if metric['iou']> global_val_score.get('iou', -1):

                # ---- 1) sel_metric 主 best（你的逻辑保持不变）----
                ckpt_cfg = session_settings.get("checkpoint", {})
                sel_metric = ckpt_cfg.get("metric", "f1")
                sel_mode_cfg = ckpt_cfg.get("mode", "auto")

                # ---- optional: alias old metric names to new row_length2-style names ----
                # ---- optional: define a custom metric as weighted sum of existing metrics ----
                # Example in yaml:
                # checkpoint:
                #   metric: custom_score
                #   mode: max
                #   custom_metric:
                #     name: custom_score
                #     weights:
                #       ACCseg: 0.5
                #       ACClen: 0.5
                custom_cfg = ckpt_cfg.get('custom_metric', None)
                if isinstance(custom_cfg, dict) and custom_cfg.get('weights', None):
                    custom_name = str(custom_cfg.get('name', 'custom_score'))
                    weights = custom_cfg.get('weights', {})
                    s = 0.0
                    wsum = 0.0
                    for k, w in weights.items():
                        if k not in metric:
                            raise KeyError(f"[checkpoint.custom_metric] metric '{k}' not found in eval metrics. Available: {list(metric.keys())}")
                        ww = float(w)
                        s += ww * float(metric[k])
                        wsum += abs(ww)
                    if wsum > 0:
                        metric[custom_name] = s / wsum
                    else:
                        metric[custom_name] = float('nan')

                # safety: make sure selected metric exists
                if sel_metric not in metric:
                    print(f"[WARN] checkpoint.metric '{sel_metric}' not in eval metrics; fallback to 'f1'. Available: {list(metric.keys())}")
                    sel_metric = 'f1'


                def _infer_mode(metric_name: str, mode_cfg: str):
                    """Infer whether to MIN or MAX the selected metric.

                    - If mode_cfg is explicitly 'min'/'max', obey it.
                    - Otherwise, treat loss/MAE/MRE/RMSE as minimization targets; ACC/F1/IoU/Dice etc. as maximization targets.

                    This is required because the new row-length metrics are named like MAElen/MRElen/ACClen/MAEseg/MREseg/ACCseg.
                    """
                    if mode_cfg and str(mode_cfg).lower() in ("min", "max"):
                        return str(mode_cfg).lower()

                    mn = str(metric_name).lower()
                    if mn == "val_loss":
                        return "min"
                    if mn.startswith(("mae", "mre", "rmse")):
                        return "min"
                    if mn.endswith(("_mae", "_mre", "_rmse")):
                        return "min"
                    # accuracy-like metrics and typical segmentation scores
                    return "max"


                sel_mode = _infer_mode(sel_metric, sel_mode_cfg)

                if "best_value" not in global_val_score:
                    global_val_score["best_value"] = (float("inf") if sel_mode == "min" else -float("inf"))

                current_value = float(metric[sel_metric])
                best_value = float(global_val_score["best_value"])
                is_better = (current_value < best_value) if sel_mode == "min" else (current_value > best_value)

                if is_better:
                    # 可选：保存预测可视化（只在主 best 时保存）
                    save_pred_when_best = bool(ckpt_cfg.get("save_pred_when_best", True))
                    if save_pred_when_best:
                        base_save_dir = "4single_predictions"
                        run_number = get_next_run_number(base_save_dir)
                        save_dir = os.path.join(base_save_dir, f'run_{run_number}')
                        for pred_dict in prediction_masks:
                            save_single_subimage(pred_dict, save_dir)

                    global_val_score = {
                        **metric,
                        'train_loss': train_loss,
                        'epoch': epoch,
                        'best_value': current_value,
                        'best_metric': sel_metric,
                        'best_mode': sel_mode
                    }

                    if session_settings['network']['pretrained']['save'] == True:
                        trained_model_name = f"{session_name}_{sel_metric}_{current_value:.4f}.pth".replace("/", "_")
                        checkpoint_dir = os.path.join(pretrained_path, 'all')
                        os.makedirs(checkpoint_dir, exist_ok=True)
                        checkpoint_name = os.path.join(checkpoint_dir, trained_model_name)

                        torch.save(model.state_dict(), checkpoint_name)
                        print("[INF] weights stored at: " + checkpoint_name)
                        global_val_score['model'] = {'path': checkpoint_name, 'name': trained_model_name}

                # ---- 2) 额外：单独维护 best_f1（不影响主 best）----
                # 你想“F1也保留”，就用 global_val_score["best_f1"] 单独跟踪
                '''
                cur_f1 = float(metric["f1"])
                best_f1 = float(global_val_score.get("best_f1", -float("inf")))

                if cur_f1 > best_f1:
                    global_val_score["best_f1"] = cur_f1
                    global_val_score["best_f1_epoch"] = epoch

                    if session_settings['network']['pretrained']['save'] == True:
                        trained_model_name_f1 = f"{session_name}_f1_{cur_f1:.4f}.pth".replace("/", "_")
                        checkpoint_dir = os.path.join(pretrained_path, 'all')
                        os.makedirs(checkpoint_dir, exist_ok=True)
                        checkpoint_name_f1 = os.path.join(checkpoint_dir, trained_model_name_f1)

                        torch.save(model.state_dict(), checkpoint_name_f1)
                        print("[INF] weights stored at: " + checkpoint_name_f1)
                        global_val_score["model_f1"] = {'path': checkpoint_name_f1, 'name': trained_model_name_f1}
'
                def _infer_mode(metric_name: str, mode_cfg: str):
                    if mode_cfg and mode_cfg.lower() in ("min", "max"):
                        return mode_cfg.lower()
                    # auto
                    if metric_name == "val_loss" or metric_name.endswith("_mae") or metric_name.endswith("_rmse"):
                        return "min"
                    return "max"


                ckpt_cfg = session_settings.get("checkpoint", {})
                sel_metric = ckpt_cfg.get("metric", "f1")
                sel_mode_cfg = ckpt_cfg.get("mode", "auto")
                sel_mode = _infer_mode(sel_metric, sel_mode_cfg)

                # 初始化 best 值（你原来 global_val_score['f1']=0；这里要兼容 min 指标）
                if "best_value" not in global_val_score:
                    global_val_score["best_value"] = (float("inf") if sel_mode == "min" else -float("inf"))

                current_value = float(metric[sel_metric])
                best_value = float(global_val_score["best_value"])

                is_better = (current_value < best_value) if sel_mode == "min" else (current_value > best_value)

                if is_better:
                    save_pred_when_best = bool(ckpt_cfg.get("save_pred_when_best", True))
                    if save_pred_when_best:
                        base_save_dir = "1single_predictions"
                        run_number = get_next_run_number(base_save_dir)
                        save_dir = os.path.join(base_save_dir, f'run_{run_number}')
                        for pred_dict in prediction_masks:
                            save_single_subimage(pred_dict, save_dir)

                    global_val_score = {
                        **metric,
                        'train_loss': train_loss,
                        'epoch': epoch,
                        'best_value': current_value,
                        'best_metric': sel_metric,
                        'best_mode': sel_mode
                    }

                    if session_settings['network']['pretrained']['save'] == True:
                        # 文件名也带上选择指标，避免你之后找不到“按哪个指标保存的”
                        trained_model_name = f"{session_name}_{sel_metric}_{current_value:.4f}.pth"
                        trained_model_name = trained_model_name.replace("/", "_")
                        checkpoint_dir = os.path.join(pretrained_path, 'all')
                        if not os.path.isdir(checkpoint_dir):
                            os.makedirs(checkpoint_dir)
                        checkpoint_name = os.path.join(checkpoint_dir, trained_model_name)

                        torch.save(model.state_dict(), checkpoint_name)
                        print("[INF] weights stored at: " + checkpoint_name)
                        global_val_score['model'] = {'path': checkpoint_name, 'name': trained_model_name}


                    # 保存验证结果
                    base_save_dir = "2single_predictions"
                    run_number = get_next_run_number(base_save_dir)
                    save_dir = os.path.join(base_save_dir, f'run_{run_number}')

                    # 保存单个子图像预测结果
                    for pred_dict in prediction_masks:
                        save_single_subimage(pred_dict, save_dir)

                    # 更新全局验证分数
                    global_val_score = {
                        **metric,  # 包含f1, iou, precision, recall, dice, accuracy, val_loss等
                        'train_loss': train_loss,
                        'epoch': epoch
                    }

                    if session_settings['network']['pretrained']['save'] == True:
                        # model name
                        # trained_model_name = '%s_f1_%03d.pth'%(session_name,(metric['f1']*100))
                        trained_model_name = '%s_f1_%03d.pth' % (session_name, int(metric['f1'] * 100))
                        # build model path
                        checkpoint_dir = os.path.join(pretrained_path, 'all')
                        if not os.path.isdir(checkpoint_dir):
                            os.makedirs(checkpoint_dir)
                        # Build full model path
                        checkpoint_name = os.path.join(checkpoint_dir, trained_model_name)
                        # save model weights
                        torch.save(model.state_dict(),
                                   checkpoint_name)  # torch.save(model.state_dict(), trained_weights)
                        print("[INF] weights stored at: " + checkpoint_name)
                        # keep the best model for later
                        global_val_score['model'] = {'path': checkpoint_name, 'name': trained_model_name}
                        '''


    except KeyboardInterrupt:
        print("[INF] CTR + C")

    # Save best model
    if session_settings['network']['pretrained']['save'] == True:

        destination = os.path.join(
            pretrained_path,
            session_settings['network']['pretrained']['file'] + '.pth'
        )
        try:
            shutil.copy(global_val_score['model']['path'], destination)
        except:
            print("[Error] File not copied: " + destination)

        print("[INF] Saved best model to : " + destination)

    text_to_store = {}
    bands = ' '.join([key for key, value in session_settings['network']['bands'].items() if value == True])
    index = ' '.join([key for key, value in session_settings['network']['index'].items() if value == True])
    text_to_store = {
        'model': session_settings['network']['model'],
        'session': session_name,
        'f1': global_val_score['f1'],
        'iou': global_val_score['iou'],
        'precision': global_val_score['precision'],
        'recall': global_val_score['recall'],
        'dice': global_val_score['dice'],
        'accuracy': global_val_score['accuracy'],
                'val_loss': global_val_score['val_loss'],
        'train_loss': global_val_score['train_loss'],
        'epoch': f"{global_val_score['epoch']}/{epochs}",
        'drop_rate': session_settings['network']['drop_rate'],
        'lr': session_settings['optimizer']['lr'],
        'w_decay': session_settings['optimizer']['w_decay'],
        'bands': bands + ' ' + index
    }
    output_txt = saver_handler.save_results(text_to_store)

    print("[INF] " + output_txt)


