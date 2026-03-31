import os
import json
from typing import Dict, Any, List, Optional

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from openai import OpenAI


class LLMTranslator:
    def __init__(self, model_type: str, config_path: str = "config.json"):
        self.model_type = model_type
        self.config = self._load_config(config_path)
        self.model = None
        self.tokenizer = None
        self.client = None
        self._initialize_model()

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration from JSON file"""
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                return json.load(f)

        # config.json が無いときのデフォルト設定
        return {
            "swallow": {
                "model_name": "tokyotech-llm/Swallow-7b-instruct-hf",
                "temperature": 0.7,
                "top_p": 0.9,
                "max_new_tokens": 1024
            },
            "chatgpt-41": {
                "model_name": "gpt-4.1-nano",
                "temperature": 0.7,
                "max_output_tokens": 1024
            },
            "gpt-5": {
                "model_name": "gpt-5.4",
                "reasoning_effort": "medium",
                "verbosity": "medium",
                "max_output_tokens": 1024
            }
        }

    def _initialize_model(self):
        """Initialize the selected model"""
        if self.model_type == "swallow":
            model_config = self.config["swallow"]
            self.tokenizer = AutoTokenizer.from_pretrained(model_config["model_name"])
            self.model = AutoModelForCausalLM.from_pretrained(
                model_config["model_name"],
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                device_map="auto"
            )

        elif self.model_type in ["chatgpt-41", "gpt-5"]:
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY environment variable is not set")
            self.client = OpenAI(api_key=api_key)

        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    def translate(
        self,
        prompt: str,
        num_candidates: int = 3,
        temperatures: Optional[List[float]] = None
    ) -> List[str]:
        """Translate text using the selected model"""
        if self.model_type == "swallow":
            return self._translate_with_swallow(prompt, num_candidates, temperatures)
        elif self.model_type == "chatgpt-41":
            return self._translate_with_openai(
                prompt,
                num_candidates,
                temperatures,
                model_key="chatgpt-41"
            )
        elif self.model_type == "gpt-5":
            return self._translate_with_openai(
                prompt,
                num_candidates,
                temperatures,
                model_key="gpt-5"
            )
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")

    def _translate_with_swallow(
        self,
        prompt: str,
        num_candidates: int,
        temperatures: Optional[List[float]] = None
    ) -> List[str]:
        """Translate using Swallow model"""
        outputs = []
        model_config = self.config["swallow"]

        if temperatures is None:
            temperatures = [model_config.get("temperature", 0.7)] * num_candidates

        for i in range(num_candidates):
            temp = temperatures[i] if i < len(temperatures) else temperatures[-1]

            input_ids = self.tokenizer.encode(
                prompt,
                add_special_tokens=False,
                return_tensors="pt"
            )

            tokens = self.model.generate(
                input_ids.to(device=self.model.device),
                max_new_tokens=model_config.get("max_new_tokens", 1024),
                temperature=temp,
                top_p=model_config.get("top_p", 0.9),
                do_sample=True,
            )

            out = self.tokenizer.decode(tokens[0], skip_special_tokens=True)

            if "### Output:" in out:
                out = out.split("### Output:")[-1].strip()
                out = out.split("```")[0].strip()
                out = out.split("###")[0].strip()

            outputs.append(out)

        return outputs

    def _translate_with_openai(
        self,
        prompt: str,
        num_candidates: int,
        temperatures: Optional[List[float]] = None,
        model_key: str = "chatgpt-41"
    ) -> List[str]:
        """Translate using OpenAI API (gpt-4.1-nano, gpt-5.4, etc.)"""
        outputs = []
        model_config = self.config[model_key]

        if temperatures is None:
            temperatures = [0.0] * num_candidates

        for i in range(num_candidates):
            temp = temperatures[i] if i < len(temperatures) else temperatures[-1]

            if model_key == "gpt-5":
                print(
                    f"{model_key} Translation Attempt {i+1} "
                    f"(reasoning_effort={model_config.get('reasoning_effort', 'medium')}, "
                    f"verbosity={model_config.get('verbosity', 'medium')})"
                )
            else:
                print(f"{model_key} Translation Attempt {i+1} with temperature {temp}")

            request_kwargs = {
                "model": model_config["model_name"],
                "instructions": "You are a professional lyric translator.",
                "input": prompt,
            }

            # max_output_tokens は両方で共通利用可
            if "max_output_tokens" in model_config:
                request_kwargs["max_output_tokens"] = model_config["max_output_tokens"]

            # gpt-5.4 では temperature を送らない
            if model_key == "gpt-5":
                request_kwargs["reasoning"] = {
                    "effort": model_config.get("reasoning_effort", "medium")
                }
                request_kwargs["text"] = {
                    "verbosity": model_config.get("verbosity", "medium")
                }
            else:
                request_kwargs["temperature"] = temp

            response = self.client.responses.create(**request_kwargs)

            # SDK の output_text が使えればそれを優先
            out = getattr(response, "output_text", None)
            if out is None:
                # 念のためのフォールバック
                out = ""
                if hasattr(response, "output") and response.output:
                    for item in response.output:
                        if getattr(item, "type", None) == "message":
                            content = getattr(item, "content", [])
                            for c in content:
                                if getattr(c, "type", None) == "output_text":
                                    out += getattr(c, "text", "")

            outputs.append(out.strip())

        return outputs