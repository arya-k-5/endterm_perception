# Cluster jobs: learned place recognition

Step-by-step guide (written so a teammate can run it on their own Slurm account):
[PLACE_TRAINING.md](PLACE_TRAINING.md).

- `make_dataset.sbatch`: CPU array job, renders ~640k labelled frames from mazes 100-299
- `train_place.sbatch`: 1 GPU, fine-tunes DINOv2 ViT-S/14 + SALAD, then prints Recall@1/5 for
  RootSIFT+VLAD vs AnyLoc vs the fine-tuned model

Using a trained model in the agent:

```python
from train.place_model import DinoPlace               # with source/ on sys.path
model = DinoPlace.load("models/place_salad_best.pt")   # cuda / mps / cpu, no download
vec = model.describe(frame_bgr)                        # (8448,) unit vector; a list gives (N, 8448)
```
