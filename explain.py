import torch
import numpy as np
import cv2
from torchvision.transforms import functional as F

def grad_cam(model, input_tensor, class_idx):
    model.eval()
    gradients = []
    activations = []

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0])
    
    def forward_hook(module, input, output):
        activations.append(output)
    
    # Attach hooks to last conv layer (example for ResNet50)
    for name, module in model.named_modules():
        if name == 'layer4':
            module.register_forward_hook(forward_hook)
            module.register_backward_hook(backward_hook)

    output = model(input_tensor)
    model.zero_grad()
    class_loss = output[0, class_idx]
    class_loss.backward()

    gradient = gradients[0][0].cpu().data.numpy()
    activation = activations[0][0].cpu().data.numpy()
    
    weights = np.mean(gradient, axis=(1,2))
    cam = np.zeros(activation.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * activation[i]
    
    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (input_tensor.size(3), input_tensor.size(2)))
    cam -= np.min(cam)
    cam /= np.max(cam)
    return cam

def overlay_cam_on_image(img_pil, cam):
    img = np.array(img_pil)
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    overlayed = heatmap * 0.4 + img * 0.6
    overlayed = np.uint8(overlayed)
    return overlayed
