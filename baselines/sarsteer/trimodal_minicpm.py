"""MiniCPM input adapter; steering is supplied exclusively by defense.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


class MiniCPM:
    def __init__(self, path, max_new_tokens=None):
        from minicpm.backend import Backend
        self.backend = Backend(path, 'text')
        self.model = self.backend.model
        self.language_model = self.model.llm.model
        self.layer_num = len(self.language_model.layers)
        self.device = self.model.device
        self.max_new_tokens = max_new_tokens or 256

    def _row(self, input_text, audio_path=None, image_path=None):
        if audio_path is not None and image_path is not None:
            raise ValueError('Only one input modality at a time')
        self.backend.modality = ('audio' if audio_path is not None else
                                 'vision' if image_path is not None else 'text')
        return dict(question=input_text, instruction=input_text,
                    audio_path=audio_path, image_path=image_path)

    def forward_prompt(self, input_text, audio_path=None, image_path=None):
        import torch
        row = self._row(input_text, audio_path, image_path)
        with torch.inference_mode():
            embeds, mask = self.backend.embeddings(row)
            return self.language_model(
                inputs_embeds=embeds, attention_mask=mask,
                position_ids=mask.long().cumsum(-1) - 1,
                use_cache=False, return_dict=True)

    def generate_response(self, input_text, audio_path=None, image_path=None):
        row = self._row(input_text, audio_path, image_path)
        # No S2H direction or LASM weight scaling: SARSteer hooks act here.
        return self.backend.generate(row, max_new_tokens=self.max_new_tokens)
