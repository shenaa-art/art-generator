
"""
style_transfer.py
Neural Style Transfer (Gatys) simple implementation using PyTorch.
Usage:
    python style_transfer.py --content path/to/content.jpg --style path/to/style.jpg --output out.jpg --steps 500
"""

import argparse
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import torchvision.models as models
import copy



device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_image(path, imsize):
    image = Image.open(path).convert('RGB')
    loader = transforms.Compose([
        transforms.Resize(imsize),
        transforms.CenterCrop(imsize),
        transforms.ToTensor()
    ])
    image = loader(image).unsqueeze(0)  
    return image.to(device, torch.float)


def save_image(tensor, path):
    unloader = transforms.ToPILImage()
    image = tensor.cpu().clone().squeeze(0)
    image = torch.clamp(image, 0, 1)
    image = unloader(image)
    image.save(path)



def gram_matrix(input_tensor):
    b, c, h, w = input_tensor.size()
    features = input_tensor.view(b * c, h * w)
    G = torch.mm(features, features.t())
    return G.div(b * c * h * w)



class ContentLoss(nn.Module):
    def __init__(self, target):
        super().__init__()
        self.target = target.detach()
        self.loss = 0.0

    def forward(self, input):
        self.loss = nn.functional.mse_loss(input, self.target)
        return input


class StyleLoss(nn.Module):
    def __init__(self, target_feature):
        super().__init__()
        self.target = gram_matrix(target_feature).detach()
        self.loss = 0.0

    def forward(self, input):
        G = gram_matrix(input)
        self.loss = nn.functional.mse_loss(G, self.target)
        return input



def get_style_model_and_losses(cnn, normalization_mean, normalization_std,
                               style_img, content_img,
                               content_layers=['conv_4'],
                               style_layers=['conv_1', 'conv_2', 'conv_3', 'conv_4', 'conv_5']):
    
    class Normalization(nn.Module):
        def __init__(self, mean, std):
            super().__init__()
            # reshape to [C x 1 x 1]
            self.mean = torch.tensor(mean).view(-1, 1, 1).to(device)
            self.std = torch.tensor(std).view(-1, 1, 1).to(device)

        def forward(self, img):
            return (img - self.mean) / self.std

    cnn = copy.deepcopy(cnn)

    normalization = Normalization(normalization_mean, normalization_std).to(device)

    content_losses = []
    style_losses = []

    model = nn.Sequential(normalization)

    i = 0  # conv layer index
    for layer in cnn.children():
        if isinstance(layer, nn.Conv2d):
            i += 1
            name = f"conv_{i}"
        elif isinstance(layer, nn.ReLU):
            name = f"relu_{i}"
            # replace in-place ReLU with out-of-place
            layer = nn.ReLU(inplace=False)
        elif isinstance(layer, nn.MaxPool2d):
            name = f"pool_{i}"
        elif isinstance(layer, nn.BatchNorm2d):
            name = f"bn_{i}"
        else:
            name = f"layer_{i}"

        model.add_module(name, layer)

        if name in content_layers:
            target = model(content_img).detach()
            content_loss = ContentLoss(target)
            model.add_module(f"content_loss_{i}", content_loss)
            content_losses.append(content_loss)

        if name in style_layers:
            target_feature = model(style_img).detach()
            style_loss = StyleLoss(target_feature)
            model.add_module(f"style_loss_{i}", style_loss)
            style_losses.append(style_loss)

    # trim model after last loss
    for j in range(len(model) - 1, -1, -1):
        if isinstance(model[j], ContentLoss) or isinstance(model[j], StyleLoss):
            break
    model = model[:(j + 1)]

    return model, style_losses, content_losses


def run_style_transfer(cnn, normalization_mean, normalization_std,
                       content_img, style_img, input_img, num_steps=300,
                       style_weight=1e6, content_weight=1):
    print("Building the style-transfer model..")
    model, style_losses, content_losses = get_style_model_and_losses(
        cnn, normalization_mean, normalization_std, style_img, content_img)

    # input image is the parameter to optimize
    input_img = input_img.clone().requires_grad_(True).to(device)

    optimizer = optim.LBFGS([input_img])  # LBFGS often used in literature

    print("Optimizing..")
    run = [0]
    while run[0] <= num_steps:

        def closure():
            input_img.data.clamp_(0, 1)
            optimizer.zero_grad()
            model(input_img)
            style_score = 0.0
            content_score = 0.0

            for sl in style_losses:
                style_score += sl.loss
            for cl in content_losses:
                content_score += cl.loss

            style_score *= style_weight
            content_score *= content_weight

            loss = style_score + content_score
            loss.backward()

            run[0] += 1
            if run[0] % 50 == 0 or run[0] == 1 or run[0] == num_steps:
                print(f"Step {run[0]}/{num_steps} => Style Loss: {style_score.item():.4f}, Content Loss: {content_score.item():.4f}")
            return style_score + content_score

        optimizer.step(closure)

    # a final clamp
    input_img.data.clamp_(0, 1)

    return input_img.detach()



def main():
    parser = argparse.ArgumentParser(description="Neural Style Transfer (PyTorch)")
    parser.add_argument("--content", required=True, help="path to content image")
    parser.add_argument("--style", required=True, help="path to style image")
    parser.add_argument("--output", default="output.jpg", help="output path")
    parser.add_argument("--imsize", type=int, default=512, help="image size (max side), default 512")
    parser.add_argument("--steps", type=int, default=300, help="optimization steps (default 300)")
    parser.add_argument("--style_weight", type=float, default=1e6, help="weight for style loss")
    parser.add_argument("--content_weight", type=float, default=1.0, help="weight for content loss")
    args = parser.parse_args()

    imsize = args.imsize

    content_img = load_image(args.content, imsize)
    style_img = load_image(args.style, imsize)

    assert content_img.size() == style_img.size(), "Style and Content images must be same size (after resizing)."

    # input image start from content image (better) or random
    input_img = content_img.clone()

    # load pretrained vgg19
    cnn = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features.to(device).eval()
    # normalization values from ImageNet
    cnn_normalization_mean = torch.tensor([0.485, 0.456, 0.406]).to(device)
    cnn_normalization_std = torch.tensor([0.229, 0.224, 0.225]).to(device)

    output = run_style_transfer(cnn, cnn_normalization_mean, cnn_normalization_std,
                                content_img, style_img, input_img,
                                num_steps=args.steps,
                                style_weight=args.style_weight,
                                content_weight=args.content_weight)

    save_image(output, args.output)
    print(f"Saved output to {args.output}")


if __name__ == "__main__":
    main()
