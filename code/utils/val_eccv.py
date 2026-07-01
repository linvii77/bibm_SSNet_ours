import numpy as np
import torch
from medpy import metric
from scipy.ndimage import zoom

# MedPy uses np.bool which was removed in NumPy 1.24
if not hasattr(np, 'bool'):
    np.bool = bool


def calculate_metric_percase(pred, gt):
    pred = (pred > 0).astype(np.uint8)
    gt = (gt > 0).astype(np.uint8)
    if pred.sum() > 0 and gt.sum() > 0:
        dice = metric.binary.dc(pred, gt)
        hd95 = metric.binary.hd95(pred, gt)
        return dice, hd95
    return 0.0, 0.0


def test_synapse_volume(image, label, model, classes, patch_size=(256, 256)):
    """Slice-wise 2D inference on a volume tensor [B, C, D, H, W] or [C, D, H, W]."""
    image = image.cpu().numpy()
    label = label.cpu().numpy()
    while image.ndim > 3:
        image = image[0]
    while label.ndim > 3:
        label = label[0]
    prediction = np.zeros_like(label)

    for ind in range(image.shape[0]):
        slice_img = image[ind]
        x, y = slice_img.shape
        resized = zoom(slice_img, (patch_size[0] / x, patch_size[1] / y), order=0)
        input_tensor = torch.from_numpy(resized).unsqueeze(0).unsqueeze(0).float().cuda()
        model.eval()
        with torch.no_grad():
            output = model(input_tensor)
            if isinstance(output, (tuple, list)):
                output = output[0]
            out = torch.argmax(torch.softmax(output, dim=1), dim=1).squeeze(0)
            out = out.cpu().numpy()
            prediction[ind] = zoom(
                out, (x / patch_size[0], y / patch_size[1]), order=0
            )

    metric_list = []
    for cls in range(1, classes):
        metric_list.append(calculate_metric_percase(prediction == cls, label == cls))
    return metric_list


def validate_synapse_volumes(valloader, model, num_classes, patch_size):
    model.eval()
    metric_list = 0.0
    count = 0
    for sampled_batch in valloader:
        metric_i = test_synapse_volume(
            sampled_batch['image'],
            sampled_batch['label'],
            model,
            classes=num_classes,
            patch_size=patch_size,
        )
        metric_list += np.array(metric_i)
        count += 1
    if count == 0:
        return 0.0, 0.0
    metric_list = metric_list / count
    mean_dice = float(np.mean(metric_list[:, 0]))
    mean_hd95 = float(np.mean(metric_list[:, 1]))
    return mean_dice, mean_hd95
