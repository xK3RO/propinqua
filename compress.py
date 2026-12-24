from qdrant_client import models

# Qdrant can search small, lossy copies of the vectors instead of the originals.
COMPRESSIONS = {
    "none": None,
    "scalar": models.ScalarQuantization(
        scalar=models.ScalarQuantizationConfig(type=models.ScalarType.INT8)
    ),
    "binary": models.BinaryQuantization(binary=models.BinaryQuantizationConfig()),
    "product": models.ProductQuantization(
        product=models.ProductQuantizationConfig(compression=models.CompressionRatio.X16)
    ),
    "turbo": models.TurboQuantization(turbo=models.TurboQuantQuantizationConfig()),
}
