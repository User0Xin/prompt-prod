import torch
import torch.nn as nn
import clip


class ImagePrompt(nn.Module):
    def __init__(self, prompt_len, embed_dim):
        super().__init__()
        self.prompt = nn.Parameter(
            torch.randn(prompt_len, embed_dim)
        )

    def forward(self, x):
        # x: [B, D]
        B = x.size(0)
        prompt = self.prompt.unsqueeze(0).expand(B, -1, -1)
        x = x.unsqueeze(1)
        return torch.cat([prompt, x], dim=1).mean(dim=1)


class PromptCLIP(nn.Module):
    def __init__(self, classnames, device):
        super().__init__()
        self.device = device
        self.clip_model, _ = clip.load("ViT-B/32", device=device)
        for p in self.clip_model.parameters():
            p.requires_grad = False

        self.embed_dim = self.clip_model.visual.output_dim
        self.image_prompt = ImagePrompt(prompt_len=5, embed_dim=self.embed_dim)

        # text features (frozen)
        text_tokens = clip.tokenize(
            [f"a photo of a {c}" for c in classnames]
        ).to(device)
        with torch.no_grad():
            self.text_features = self.clip_model.encode_text(text_tokens)
            self.text_features = self.text_features / self.text_features.norm(dim=1, keepdim=True)

    def forward(self, images):
        img_feat = self.clip_model.encode_image(images)
        img_feat = img_feat / img_feat.norm(dim=1, keepdim=True)

        img_feat = self.image_prompt(img_feat)
        # 确保数据类型一致
        if img_feat.dtype != self.text_features.dtype:
            self.text_features = self.text_features.to(img_feat.dtype)

        logits = img_feat @ self.text_features.t()
        return logits
