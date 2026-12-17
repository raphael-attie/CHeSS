"""Loss and quality metrics of the coronal hole segmentation.

They follow the Surya coronal hole fine-tuning (``CHThresholdMetrics`` in the
branch downstream/ch_segment of surya_workshop), with probabilities in place of
its logits because the U-Net ends with a sigmoid:

    loss = bce_weight * binary cross-entropy + dice_weight * soft Dice loss

and, on the prediction thresholded at 0.5, the IoU and the Dice coefficient.

Every function takes masks and probabilities of shape (batch, height, width, 1)
and returns one value per image. Keras averages them over the images, so an
image counts the same whatever the area of its coronal holes.
"""

from keras import ops

# Added to the numerator and denominator of every ratio of areas: an image with no coronal hole
# in the target nor in the prediction then scores a perfect match instead of 0/0.
EPS = 1e-6
PER_IMAGE = (1, 2, 3)


def bce(y_true, y_pred):
    """Binary cross-entropy, averaged over the pixels of each image."""
    return ops.mean(ops.binary_crossentropy(y_true, y_pred), axis=PER_IMAGE)


def _dice(y_true, y_pred):
    intersection = ops.sum(y_true * y_pred, axis=PER_IMAGE)
    return (2 * intersection + EPS) / (ops.sum(y_true, axis=PER_IMAGE) + ops.sum(y_pred, axis=PER_IMAGE) + EPS)


def dice_loss(y_true, y_pred):
    """Soft Dice loss: 1 - Dice coefficient of the probabilities, which is differentiable.

    Coronal holes cover a few percent of an image. This ratio of areas keeps the model from
    settling on "no coronal hole anywhere", which the cross-entropy alone rewards.
    """
    return 1 - _dice(y_true, y_pred)


def bce_dice_loss(bce_weight=1.0, dice_weight=1.0):
    """Weighted sum of the binary cross-entropy and of the soft Dice loss."""

    def loss(y_true, y_pred):
        return bce_weight * bce(y_true, y_pred) + dice_weight * dice_loss(y_true, y_pred)

    return loss


def _threshold(y_pred):
    return ops.cast(y_pred > 0.5, y_pred.dtype)


def iou(y_true, y_pred):
    """Intersection over union of the target and of the prediction thresholded at 0.5."""
    predicted = _threshold(y_pred)
    intersection = ops.sum(y_true * predicted, axis=PER_IMAGE)
    union = ops.sum(y_true, axis=PER_IMAGE) + ops.sum(predicted, axis=PER_IMAGE) - intersection
    return (intersection + EPS) / (union + EPS)


def dice_coef(y_true, y_pred):
    """Dice coefficient of the target and of the prediction thresholded at 0.5."""
    return _dice(y_true, _threshold(y_pred))
