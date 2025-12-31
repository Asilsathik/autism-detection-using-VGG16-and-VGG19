"""
model.py

Builds an image classification model using Transfer Learning
with VGG16 or VGG19 as the backbone.
"""

from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import VGG16, VGG19


def build_model(
    backbone: str = "vgg16",
    input_shape: tuple = (224, 224, 3),
    num_classes: int = 2,
    lr: float = 1e-4,
    freeze_base: bool = True,
    dropout: float = 0.5
):
    """
    Builds and returns a compiled Keras model.

    Parameters
    ----------
    backbone : str
        Backbone architecture ('vgg16' or 'vgg19')

    input_shape : tuple
        Input image shape (height, width, channels)

    num_classes : int
        Number of output classes

    lr : float
        Learning rate for Adam optimizer

    freeze_base : bool
        Whether to freeze pretrained backbone layers

    dropout : float
        Dropout rate for regularization

    Returns
    -------
    model : keras.Model
        Compiled Keras model
    """

    backbone = backbone.lower()

    # Load pretrained backbone
    if backbone == "vgg16":
        base_model = VGG16(
            weights="imagenet",
            include_top=False,
            input_shape=input_shape
        )
    elif backbone == "vgg19":
        base_model = VGG19(
            weights="imagenet",
            include_top=False,
            input_shape=input_shape
        )
    else:
        raise ValueError("Backbone must be either 'vgg16' or 'vgg19'")

    # Freeze or unfreeze base layers
    base_model.trainable = not freeze_base

    # Custom classification head
    x = base_model.output
    x = layers.Flatten(name="flatten")(x)

    x = layers.Dense(512, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)

    x = layers.Dense(256, activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(dropout)(x)

    # Output layer
    if num_classes == 1:
        outputs = layers.Dense(1, activation="sigmoid")(x)
        loss_fn = "binary_crossentropy"
    else:
        outputs = layers.Dense(num_classes, activation="softmax")(x)
        loss_fn = "categorical_crossentropy"

    # Build and compile model
    model = models.Model(inputs=base_model.input, outputs=outputs)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=lr),
        loss=loss_fn,
        metrics=["accuracy"]
    )

    return model
