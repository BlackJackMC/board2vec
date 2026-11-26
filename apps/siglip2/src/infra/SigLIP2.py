import io
from collections.abc import Sequence
from typing import Literal, overload

import torch
from app.interfaces.classification_model import ClassificationModelGateway
from infra.region_crop import prepare_region_mask, validate_batch_crop_size
from PIL import Image
from transformers import AutoModel, AutoProcessor, AutoTokenizer

from packages.domain.bounding_box import BoundingBox
from packages.domain.entities import Board
from packages.domain.region_type import RegionType


class SigLIP2(ClassificationModelGateway):
    def __init__(self):
        self.model_id = "google/siglip2-base-patch16-224"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModel.from_pretrained(self.model_id)
        self.model = self.model.to(self.device)
        self.model.eval()

        # Should not be hardcoded, but Im too lazy
        self.prompts = [
            [
                "Handwritten words and sentences written with a marker on a whiteboard.",
                "A close-up of handwritten text, letters, and notes on a whiteboard.",
                "Handwritten mathematical equations and symbols on a whiteboard.",
            ],
            [
                "A hand-drawn diagram, illustration, or sketch on a whiteboard.",
                "A drawing of shapes, arrows, graphs, and geometric figures.",
                "A hand-drawn flowchart or visual diagram on a whiteboard.",
            ],
        ]

        class_embeddings = []
        with torch.no_grad():
            for class_prompts in self.prompts:
                prompt_input = self.tokenizer(
                    class_prompts,
                    padding="max_length",
                    truncation=True,
                    max_length=64, # SigLIP2 expected token length is 64
                    return_tensors="pt"
                ).to(self.device)

                raw_embeddings = self.model.get_text_features(**prompt_input).pooler_output
                norm_embeddings = raw_embeddings / raw_embeddings.norm(p=2, dim=-1, keepdim=True)
                mean_embedding = norm_embeddings.mean(dim=0)
                mean_embedding = mean_embedding / mean_embedding.norm(p=2, dim=-1, keepdim=True)
                class_embeddings.append(mean_embedding)

            self.prompts_embeddings = torch.stack(class_embeddings, dim=0)

    @overload
    def predict(
        self,
        board: Board,
        bounding_box: Sequence[BoundingBox],
        return_probs: Literal[False] = False,
    ) -> Sequence[RegionType]: ...

    @overload
    def predict(
        self,
        board: Board,
        bounding_box: Sequence[BoundingBox],
        return_probs: Literal[True],
    ) -> tuple[Sequence[RegionType], Sequence[Sequence[float]]]: ...

    def predict(
        self,
        board: Board,
        bounding_box: Sequence[BoundingBox],
        return_probs: bool = False,
    ) -> Sequence[RegionType] | tuple[Sequence[RegionType], Sequence[Sequence[float]]]:
        if not bounding_box:
            return ([], []) if return_probs else []

        validate_batch_crop_size(bounding_box)
        with Image.open(io.BytesIO(board.data)) as source:
            board_image = source.convert("RGB")

        cropped_images = []
        for box in bounding_box:
            mask, coords = prepare_region_mask(board_image.size, box)
            
            masked_image = Image.new("RGB", board_image.size, (0, 0, 0))
            masked_image.paste(board_image, mask=mask)
            
            cropped_images.append(masked_image.crop(coords))

        image_input = self.processor(images=cropped_images, return_tensors="pt").to(self.device)

        with torch.no_grad():
            raw_image_features = self.model.get_image_features(
                **image_input, return_dict=True
            ).pooler_output
            image_embeddings = raw_image_features / raw_image_features.norm(p=2, dim=-1, keepdim=True)

        cosine_similarities = torch.matmul(image_embeddings, self.prompts_embeddings.T)

        logit_scale = self.model.logit_scale.exp()
        logit_bias = self.model.logit_bias
        logits = (cosine_similarities * logit_scale) + logit_bias

        probabilities = torch.softmax(logits, dim=-1)
        predicted_indices = torch.argmax(probabilities, dim=-1)

        regions = [RegionType(idx.item()) for idx in predicted_indices]
        if return_probs:
            return regions, probabilities.tolist()
        return regions
