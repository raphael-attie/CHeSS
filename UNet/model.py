import numpy as np
from keras import Model, layers, ops, saving

# Momentum of the moving averages that batch normalization uses outside of training. With the
# Keras default of 0.99 they need hundreds of steps to settle, that is tens of epochs of the
# CH_Datasets (about 10 steps per epoch): until then the validation metrics stay near zero while
# the training metrics improve.
BN_MOMENTUM = 0.9


@saving.register_keras_serializable(package="CHeSS")
class DiskStandardization(layers.Layer):
    """Standardizes the first input channel (AIA 193) of each image with the statistics of its own disk.

    The median and the robust standard deviation (1.4826 times the median absolute deviation) are
    those of the pixels of the image within disk_radius of its centre, in units of half its side:
    0.875, 224 pixels at 512 x 512, keeps the inner 92 to 95 % of the solar radius, whatever the
    distance to the Sun. The other channels are standardized with fixed statistics, as by
    layers.Normalization.

    :param others: (centre, spread) of each channel after the first
    :param disk_radius: radius of the disk used for the statistics, in units of half the image side
    """

    def __init__(self, others=(), disk_radius=0.875, **kwargs):
        super().__init__(**kwargs)
        self.others = [tuple(float(v) for v in pair) for pair in others]
        self.disk_radius = disk_radius

    def build(self, input_shape):
        height, width = input_shape[1], input_shape[2]
        y, x = np.indices((height, width))
        radius = np.hypot(y - (height - 1) / 2, x - (width - 1) / 2)
        self.disk = np.flatnonzero(radius < self.disk_radius * min(height, width) / 2).astype("int32")

    def call(self, inputs):
        first = inputs[..., 0]
        pixels = ops.take(ops.reshape(first, (ops.shape(first)[0], -1)), self.disk, axis=1)
        middle = self.disk.size // 2
        median = ops.sort(pixels, axis=-1)[:, middle]
        mad = ops.sort(ops.abs(pixels - median[:, None]), axis=-1)[:, middle]
        spread = ops.maximum(1.4826 * mad, 1e-6)
        channels = [(first - median[:, None, None]) / spread[:, None, None]]
        for k, (centre, other_spread) in enumerate(self.others, start=1):
            channels.append((inputs[..., k] - centre) / other_spread)
        return ops.stack(channels, axis=-1)

    def get_config(self):
        return super().get_config() | {"others": self.others, "disk_radius": self.disk_radius}


def conv_block(inputs, n_filters, ksize=3, kinit='HeNormal', activation=True, batch_norm=True):
    """
    Block of convolution with optional BN and activation
    see unet_model() for description of full input list
    """
    x = layers.Conv2D(n_filters, ksize, padding='same', kernel_initializer=kinit)(inputs)
    return normalize_activate(x, batch_norm=batch_norm, activation=activation)


def normalize_activate(x, batch_norm=True, activation=True):
    """Optional BN and activation: after a convolution in the U-Net, before it in a residual block."""
    if batch_norm:
        x = layers.BatchNormalization(momentum=BN_MOMENTUM)(x)
    if activation:
        x = layers.Activation('relu')(x)
    return x


def residual_block(inputs, n_filters, ksize=3, kinit='HeNormal', batch_norm=True, pre_activation=True):
    """
    Residual unit of ResUNet (Zhang et al. 2018, arXiv:1711.10684), with the full pre-activation of
    He et al. 2016 (arXiv:1603.05027): BN - ReLU - conv - BN - ReLU - conv, added to a shortcut.
    Nothing follows the addition, so the sums of the successive units are linked by their shortcuts
    alone, and each unit starts by normalizing what it gets.

    The number of filters changes in every unit of this model, so the shortcut is always a projection:
    a 1x1 convolution of the inputs of the unit, followed by a batch normalization. That one puts the
    shortcut on the scale of the other branch. Without it, the shortcut had 3 to 12 times the RMS of
    the branch at every addition of the trained models, which made of the Res-UNet mostly a chain of
    1x1 convolutions.

    :param pre_activation: set it to False for the unit that takes the image, which is not to be
                        rectified: that unit is conv - BN - ReLU - conv.
    see unet_model() for description of full input list
    """
    x = inputs
    if pre_activation:
        x = normalize_activate(x, batch_norm=batch_norm)
    x = conv_block(x, n_filters, ksize=ksize, kinit=kinit, batch_norm=batch_norm, activation=True)
    x = layers.Conv2D(n_filters, ksize, padding='same', kernel_initializer=kinit)(x)
    shortcut = conv_block(inputs, n_filters, ksize=1, kinit=kinit, batch_norm=batch_norm, activation=False)
    return layers.Add()([x, shortcut])


def contracting_miniblock(inputs, n_filters, ksize=3, kinit='HeNormal',
                          batch_norm=True, max_pooling=True, res_block=False, dropout=0, pre_activation=True):
    """
    Elementary block of the encoder: two convolution blocks, or one residual block, before max pooling.
    Can toggle BN, max pooling, res block.
    see unet_model() and residual_block() for description of full input list
    """
    if res_block:
        x = residual_block(inputs, n_filters, ksize=ksize, kinit=kinit, batch_norm=batch_norm,
                           pre_activation=pre_activation)
    else:
        x = conv_block(inputs, n_filters, ksize=ksize, kinit=kinit, batch_norm=batch_norm, activation=True)
        x = conv_block(x, n_filters, ksize=ksize, kinit=kinit, batch_norm=batch_norm, activation=True)
    if dropout > 0:
        x = layers.Dropout(dropout)(x)
    # Use the unpooled layer output for skip connection, make it the 2nd output.
    skip_connection = x
    if max_pooling:
        output = layers.MaxPooling2D(pool_size=(2, 2))(x)
    else:
        output = x

    return output, skip_connection


def expanding_miniblock(inputs, skip_connection,
                        n_filters=64, ksize=3, kinit='HeNormal',
                        activation=True, transpose_conv=False, batch_norm=True, res_block=False):
    """
    Elementary block of the decoder. With optional activation, transpose convolution instead of UpSampling + conv, BN.
    see unet_model() for description of full input list
    """

    # Start with upsampling to double the size of the image
    # Upsampling kernel_size fixed at 2, different from the user-set kernel sizes, due to size requirements
    if transpose_conv:
        up = layers.Conv2DTranspose(n_filters, kernel_size=2, strides=(2, 2), padding='same',
                                    kernel_initializer=kinit)(inputs)
    else:
        up = layers.UpSampling2D((2, 2), interpolation="bilinear")(inputs)
        up = layers.Conv2D(n_filters, kernel_size=2, padding='same', kernel_initializer=kinit)(up)
    # Merge the skip connection from previous block to prevent information loss (cropping if needed)
    merge = layers.concatenate([up, skip_connection], axis=3)
    if res_block:
        return residual_block(merge, n_filters, ksize=ksize, kinit=kinit, batch_norm=batch_norm)
    # Add 2 Conv layers with relu activation and HeNormal initialization
    conv = conv_block(merge, n_filters, ksize=ksize, kinit=kinit, activation=activation, batch_norm=batch_norm)
    return conv_block(conv, n_filters, ksize=ksize, kinit=kinit, batch_norm=batch_norm, activation=True)


def unet_model(input_shape, n_classes, filters,
               ksize=3, batch_norm=True, max_pools=None,
               kinit='HeNormal', res_block=False, transpose_conv=False, final_activation='sigmoid',
               dropout=None, input_statistics=None, per_image=False):

    """
    Creates the U-Net model made of:
    (1) contracting branch: stack of contracting, downsampling mini blocks
    (2) expanding branch: stack of expanding, upsampling mini blocks
    (3) A convolution that brings back the number of filters to the number of classes

    The model is returned uncompiled: the loss, optimizer and metrics belong to the training script.

    :param input_shape: shape of one input image, without the batch dimension, e.g. (512, 512, 1).
                        The height and width must be divisible by 2 for each max pooling.
    :param n_classes: number of classes. Set it to 1 for binary classification.
    :param filters: Tuple of number of filters, the last element represents the brige of the U-Net.
    :param ksize: kernel sizes for the convolution
    :param batch_norm: toggle batch normalization
    :param max_pools: tuple of True/False to enable/disable max pooling in encoder block. You must have as many
                        elements as in the layer_filters. Default: all but the last one, the bridge.
    :param kinit: kernel initializer
    :param res_block: replace the two convolution blocks of each level, in the encoder, the bridge and the
                        decoder, by one residual block of as many convolutions. See residual_block().
    :param transpose_conv: determines whether you upsample with transpose convolution or with UpSampling2D + convolution
    :param final_activation: output layer activation function
    :param dropout: tuple of dropout rates, one per mini block of the encoder. Default: no dropout.
    :param input_statistics: (centre, spread) of each input channel. The first layer then subtracts its centre
                        from each channel and divides it by its spread. These constants are saved with the
                        model, which takes the same inputs as without them. Default: inputs used as they are.
    :param per_image: standardize the first channel (AIA 193) of each image with the statistics of its own disk
                        instead (DiskStandardization), the others with input_statistics.
    """

    if max_pools is None:
        max_pools = [True] * (len(filters) - 1) + [False]
    if dropout is None:
        dropout = [0] * len(filters)

    inputs = layers.Input(shape=input_shape)

    # Contracting branch: stack the encoder mini blocks
    skips = []
    x = [inputs, 0]
    if input_statistics is not None:
        centres, spreads = zip(*input_statistics)
        if per_image:
            x[0] = DiskStandardization(others=input_statistics[1:])(inputs)
        else:
            x[0] = layers.Normalization(mean=centres, variance=[spread ** 2 for spread in spreads])(inputs)
    for level, (nf, mp, do) in enumerate(zip(filters, max_pools, dropout)):
        x = contracting_miniblock(x[0], n_filters=nf, ksize=ksize, kinit=kinit,
                                  batch_norm=batch_norm, max_pooling=mp, res_block=res_block,
                                  dropout=do, pre_activation=level > 0)
        skips.append(x[1])

    # Exanding branch: decoder stacks the upsampling mini blocks with decreasing nb of filters.
    x = skips[-1]
    skips = reversed(skips[:-1])
    # Nb of filters for the decoder branch. Derived from those in the encoder branch
    up_filters = reversed(filters[:-1])
    for nf, skip in zip(up_filters, skips):
        x = expanding_miniblock(x, skip, n_filters=nf, ksize=ksize, kinit=kinit, batch_norm=batch_norm,
                                transpose_conv=transpose_conv, res_block=res_block)

    if res_block:
        # The last residual block ends with an addition: normalize and rectify it as a next block would.
        x = normalize_activate(x, batch_norm=batch_norm)
    # This layer is present in the original implementation. On RGB people images, turned out to give much
    # less accuracy. Removing for now, but may need some testing on the medical imagery samples, closer to sun-like images
    # if not res_block:
    #     x = layers.Conv2D(2, 3, activation='relu', padding='same')(x)
    # complete the model with a 1x1 conv layer with the number of filters equal to the number of classes
    x = layers.Conv2D(n_classes, 1, activation=final_activation, padding='same')(x)

    return Model(inputs=inputs, outputs=x)
