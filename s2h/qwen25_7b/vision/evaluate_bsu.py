"""Standalone BSU evaluation; does not generate an ASR summary."""
from s2h.bsu import main

if __name__ == "__main__":
    main(default_input="s2h/vision/outputs/figstep/inference_beta_0.1.json")
