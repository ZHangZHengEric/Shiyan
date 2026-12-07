"""An image-conditioned mesh memorization baseline with explicit topology."""

import torch
from torch import nn


class ViewEncoder(nn.Module):
    def __init__(self, classes):
        super().__init__()
        layers = []
        channels = 3
        for width in (32, 48, 80, 128):
            layers.extend(
                (
                    nn.Conv2d(channels, width, 3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.SiLU(),
                    nn.Conv2d(width, width, 3, padding=1, bias=False),
                    nn.BatchNorm2d(width),
                    nn.SiLU(),
                )
            )
            channels = width
        self.backbone = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Linear(channels * 2, channels), nn.SiLU(), nn.Linear(channels, classes)
        )

    def forward(self, images):
        features = self.backbone(images)
        return self.classifier(
            torch.cat((features.mean(dim=(-2, -1)), features.amax(dim=(-2, -1))), dim=1)
        )


class MeshDecoder(nn.Module):
    def __init__(self, vertex_counts, face_counts):
        super().__init__()
        self.vertex_counts = tuple(vertex_counts)
        self.face_counts = tuple(face_counts)
        bits = max(1, (max(vertex_counts) - 1).bit_length())
        self.register_buffer("bit_values", 1 << torch.arange(bits))
        self.vertices = nn.Parameter(
            torch.empty(sum(vertex_counts), 3).uniform_(-0.15, 0.15)
        )
        self.colors = nn.Parameter(
            torch.empty(sum(vertex_counts), 3).uniform_(0.3, 0.7)
        )
        self.corner_logits = nn.Parameter(
            torch.empty(sum(face_counts), 3, bits).uniform_(-0.5, 0.5)
        )

    def faces(self):
        return ((self.corner_logits > 0) * self.bit_values).sum(dim=-1)

    def forward(self, index):
        first_vertex = sum(self.vertex_counts[:index])
        first_face = sum(self.face_counts[:index])
        vertex = slice(first_vertex, first_vertex + self.vertex_counts[index])
        face = slice(first_face, first_face + self.face_counts[index])
        faces = ((self.corner_logits[face] > 0) * self.bit_values).sum(dim=-1)
        return self.vertices[vertex], faces, self.colors[vertex].clamp(0, 1)


class DirectMesh(nn.Module):
    def __init__(self, vertex_counts, face_counts):
        super().__init__()
        self.image_encoder = ViewEncoder(len(vertex_counts))
        self.mesh_decoder = MeshDecoder(vertex_counts, face_counts)

    def forward(self, images):
        scores = self.image_encoder(images).mean(dim=0)
        index = scores.argmax().item()
        return index, self.mesh_decoder(index)
