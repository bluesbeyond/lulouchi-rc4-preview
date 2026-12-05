from torchvision.models import resnet50


def build_model(num_classes=10184):
    """TorchVision ResNet-50 v1.5 with random initialization throughout."""
    return resnet50(weights=None, num_classes=num_classes)
