from PIL import Image

import torch
from torch import nn
from torchvision import models, transforms


classes = ['beer-bottle', 'book', 'can', 'cardboard', 'egg', 'flower', 'food-peels', 'fruit', 'jute', 'leaf', 'meat', 'newspaper', 'paper-plate', 'pizza-box', 'plant', 'plastic-bag', 'plastic-bottle', 'spoilt-food', 'steel-container', 'thermocol']

test_transforms = transforms.Compose([transforms.Resize(255),
                                      transforms.CenterCrop(224),
                                      transforms.ToTensor(),
                                      transforms.Normalize([0.485, 0.456, 0.406],
                                                           [0.229, 0.224, 0.225])])


def load_model(path='model_final.pt'):
    # No pretrained download needed: model_final.pt holds every weight, including the DenseNet features.
    model = models.densenet121(weights=None)
    model.classifier = nn.Sequential(nn.Linear(1024, 256),
                                     nn.ReLU(),
                                     nn.Dropout(0.2),
                                     nn.Linear(256, len(classes)),
                                     nn.LogSoftmax(dim=1))
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    model.eval()
    return model


def predict(model, image, k=3):
    """Return the top-k (class, confidence %) guesses for a PIL image or file-like object."""
    img = image if isinstance(image, Image.Image) else Image.open(image)
    batch_t = torch.unsqueeze(test_transforms(img.convert('RGB')), 0)

    with torch.no_grad():
        out = model(batch_t)

    prob = torch.nn.functional.softmax(out, dim=1)[0] * 100
    top = torch.topk(prob, k)
    return [(classes[i], p.item()) for p, i in zip(top.values, top.indices)]
