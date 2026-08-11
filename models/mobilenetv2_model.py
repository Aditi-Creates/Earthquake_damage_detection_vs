import tensorflow as tf

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import GlobalAveragePooling2D
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Dropout
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.models import Model

# Number of damage classes
NUM_CLASSES = 7


# Build MobileNetV2 Model
def build_model():

    # Load pretrained MobileNetV2
    base_model = MobileNetV2(

        weights="imagenet",

        include_top=False,

        input_shape=(224, 224, 3)

    )

    # Freeze all pretrained layers
    base_model.trainable = False

    # Feature Extraction
    x = base_model.output

    # Global Average Pooling
    x = GlobalAveragePooling2D()(x)

    # Fully Connected Layer
    x = Dense(

        256,

        activation="relu"

    )(x)

    # Batch Normalization
    x = BatchNormalization()(x)

    # Dropout
    x = Dropout(

        0.40

    )(x)

    # Second Dense Layer
    x = Dense(

        128,

        activation="relu"

    )(x)

    # Dropout
    x = Dropout(

        0.30

    )(x)

    # Output Layer
    outputs = Dense(

        NUM_CLASSES,

        activation="softmax"

    )(x)

    # Create Model
    model = Model(

        inputs=base_model.input,

        outputs=outputs

    )

    # Compile Model
    model.compile(

        optimizer=tf.keras.optimizers.Adam(

            learning_rate=0.001

        ),

        loss="categorical_crossentropy",

        metrics=[

            "accuracy"

        ]

    )

    return model


# Display Model Summary
if __name__ == "__main__":

    model = build_model()

    model.summary()