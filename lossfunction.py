def iou_loss(pred, target, eps=1e-6):
    pred = pred.view(-1)
    target = target.view(-1)
    intersection = (pred * target).sum()
    total = (pred + target).sum()
    union = total - intersection
    return 1 - (intersection + eps) / (union + eps)

def hybrid_saliency_loss(pred, target):
    bce = F.binary_cross_entropy(pred, target)
    ssim = SSIM(window_size=11)(pred, target)
    iou = iou_loss(pred, target)
    return bce + (1 - ssim) + iou  # SSIM is similarity, so we subtract
