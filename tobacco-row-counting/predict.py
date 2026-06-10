import os
import torch
from PIL import Image
from dataset.learning_dataset_fourloss import dataset_loader
from infer import dataset_loader_wrapper, network_wrapper
from networks.orthoseg import OrthoSeg
from utils import utils

from scipy.ndimage import gaussian_filter
def logit2label(array, thres=0.3):
    """将 logits 转为二值掩码"""
    norm_array = torch.sigmoid(array).detach().cpu().numpy()
    # 对概率做轻微平滑，sigma 不要太大
    norm_array = gaussian_filter(norm_array, sigma=1.0)
    bin_class = (norm_array >= thres).astype('uint8')
    return bin_class


def save_single_subimage(pred_mask_dict, base_dir, run_number):
    """按运行序号保存单个预测掩码"""
    save_dir = os.path.join(base_dir, f"run_{run_number}")
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    pred_mask = pred_mask_dict['mask']
    name = pred_mask_dict['name']

    if len(pred_mask.shape) > 2:
        pred_mask = pred_mask.squeeze()
    pred_mask = (pred_mask * 255).astype('uint8')

    image = Image.fromarray(pred_mask)
    image.convert('RGB')
    save_path = os.path.join(save_dir, f"{name}.png")
    image.save(save_path)
    print(f"[INFO] Saved: {save_path}")


def get_next_run_number(base_dir):
    """获取下一个运行序号"""
    if not os.path.exists(base_dir):
        return 1
    max_num = 0
    for entry in os.listdir(base_dir):
        if os.path.isdir(os.path.join(base_dir, entry)) and entry.startswith('run_'):
            try:
                num = int(entry.split('_')[1])
                if num > max_num:
                    max_num = num
            except (ValueError, IndexError):
                continue
    return max_num + 1


def infer_net(model, loader, device):
    """推理函数"""
    model.eval()
    prediction_masks = []
    with torch.no_grad():
        for batch in loader:
            img = batch['bands'].to(device)
            img_paths = batch.get('img_path', None)  # Dataset返回原图路径

            pred_mask = model(img)
            bin_pred_mask = logit2label(pred_mask, 0.5)

            # 按原图名字生成预测结果名称
            if img_paths is not None:
                for i in range(len(img_paths)):
                    orig_name = os.path.splitext(os.path.basename(img_paths[i]))[0]
                    prediction_masks.append({'mask': bin_pred_mask[i], 'name': orig_name})
            else:
                # 兼容原来的 name
                name = batch['name'][0]
                prediction_masks.append({'mask': bin_pred_mask, 'name': name})
    return prediction_masks


if __name__ == '__main__':
    data_root = "C:\\Users\GIV\Project\myproject\DL_vineyard_segmentation_study-main\dataset\learning"
    session_file = "session/dev1.yaml"
    pretrained_file = "checkpoints\\unet_bn\\finaleecheckpoints\checkpoints_aug_self100_row1\\714unett1_f1_bce_weighted5_mask15\ms\\rgb_segnet_best"
    #pretrained_file = "checkpoints\\checkpoints_nir_self20\\t1\\ms\\rgb_re_nir_segnet_best"
    #pretrained_file = "checkpoints\checkpoints_aug_preself20\\t1\ms\\rgb_segnet_best"
    #pretrained_file = "checkpoints\\checkpoints_nir_preself20\\t1\ms\\rgb_nir_segnet_best"
    #pretrained_file = "checkpoints\segnet\checkpoints_aug_self50\\t2\ms\\all\\rgb_f1_070"
    base_save_dir = "predictions2"  # 根目录，每次推理生成一个子文件夹

    # 加载配置和模型
    session_settings = utils.load_config(session_file)
    model, _, device = network_wrapper(session_settings, pretrained_file=pretrained_file)

    # 加载测试集
    val_loader = dataset_loader_wrapper(data_root, session_settings)

    # 推理
    prediction_masks = infer_net(model, val_loader, device)

    # 获取下一次运行的序号
    run_number = get_next_run_number(base_save_dir)

    # 保存预测结果
    for pred_dict in prediction_masks:
        save_single_subimage(pred_dict, base_save_dir, run_number)

    print(f"[INFO] All predictions saved to {os.path.abspath(os.path.join(base_save_dir, f'segnett1_f1__{run_number}'))}")
