# DiffScenario

Source code and sample collision videos for **DiffScenario** (*Interaction-Aware Diffusion for Safety-Critical Scenario Generation via Latent World Models*).

![Overview](assets/overall.png)

## Collision Cases

Sample collision scenarios generated in CARLA on InterFuser and Autoware (full `.mp4` files are in `videos/`):

| InterFuser (CARLA View) | InterFuser (ADS View) |
| :---: | :---: |
| ![case1_bev](assets/cases/case1_interfuser_cutin_bev.gif) | ![case1_hud](assets/cases/case1_interfuser_cutin_hud.gif) |
| [MP4](videos/case1_interfuser_cutin_bev.mp4) | [MP4](videos/case1_interfuser_cutin_hud.mp4) |

| InterFuser (Corridor Merge) | Autoware (Lane Cut-In) | Autoware (Roundabout) |
| :---: | :---: | :---: |
| ![case2](assets/cases/case2_interfuser_corridor_merge.gif) | ![case3](assets/cases/case3_autoware_lane_cutin.gif) | ![case4](assets/cases/case4_autoware_roundabout.gif) |
| [MP4](videos/case2_interfuser_corridor_merge.mp4) | [MP4](videos/case3_autoware_lane_cutin.mp4) | [MP4](videos/case4_autoware_roundabout.mp4) |

## Structure

- `dataset_process/`: Ego-centric nuPlan trajectory, ego route, and vectorized map preprocessing.
- `world_model/`: Conditional GRU rollout world model, scenario risk evaluator, and counterfactual interaction intensity evaluator.
- `diffusion/`: Conditional Temporal U-Net denoiser, two-stage training (Stage 1 pretraining + Stage 2 world-model fine-tuning), and smoothness-guided DDIM sampling.
- `diffscenario/`: Online CARLA NPC controller with PID trajectory tracking and ego-centric map/history extraction.
- `simulation/`: CARLA runner, trajectory/metrics recorder, and kinematic collision filtering.
- `integrations/`: Container runners for InterFuser and Autoware.
- `config.yaml`: Default hyperparameters matching Table 1 of the paper.
- `task.py`: Command-line entry point.

## Dataset & ADS Setup

Update the `/path/to/...` placeholders in `config.yaml` to match your local environment:

- **nuPlan Dataset**: Download the driving logs and maps from [nuPlan](https://www.nuscenes.org/nuplan) and install [nuplan-devkit](https://github.com/motional/nuplan-devkit). Set the paths under `data` (`/path/to/nuplan`, `/path/to/processed_data`) and `external.nuplan_devkit_root` (`/path/to/nuplan-devkit`) in `config.yaml`.
- **InterFuser**: Prepare the pretrained weights and agent environment from [InterFuser](https://github.com/opendilab/InterFuser), and set the container image name in `ads.interfuser.image` (`config.yaml`).
- **Autoware**: Build the Autoware Universe container and CARLA bridge following [autoware_carla_launch](https://github.com/evshary/autoware_carla_launch). Download `autoware_data/` and place the CARLA map files (`lanelet2_map.osm`, `pointcloud_map.pcd`, `map_projector_info.yaml`) under `/path/to/carla_map/<Town>/` (configured via `ads.autoware.map_root` in `config.yaml`, with CARLA listening on port `2000`).

## Usage

Install dependencies:

```bash
pip install -r requirements.txt
```

Preprocess the dataset and train the latent world model:

```bash
python task.py preprocess --splits train val test
python task.py world-model-cache --splits train val
python task.py world-model-train --out-dir /path/to/outputs/world_model
```

Evaluate open-loop ego trajectory prediction:

```bash
python task.py world-model-eval \
    --ckpt-dir /path/to/outputs/world_model \
    --data-dir /path/to/processed_data/nuplan_test \
    --max-samples 2000
```

Train the diffusion model (Stage 1 pretraining and Stage 2 fine-tuning):

```bash
python task.py diffusion-train-stage1 --out-dir /path/to/outputs/diffusion_stage1
python task.py diffusion-train-stage2 \
    --wm-ckpt-dir /path/to/outputs/world_model \
    --phase1-dir /path/to/outputs/diffusion_stage1 \
    --out-dir /path/to/outputs/diffusion_stage2
```

Run CARLA simulation on InterFuser or Autoware:

```bash
python task.py carla \
    --town Town03 \
    --ads interfuser \
    --npc_controller diffscenario_phase2 \
    --num_scenarios 100 \
    --duration 180 \
    --output_root /path/to/carla_outputs

python task.py carla \
    --town Town03 \
    --ads autoware \
    --carla_port 2000 \
    --npc_controller diffscenario_phase2 \
    --num_scenarios 100 \
    --duration 180 \
    --output_root /path/to/carla_outputs
```

Optional ablation flags in CARLA (`--npc_controller diffscenario_phase1` or `--disable_smoothness`):

```bash
python task.py carla \
    --town Town03 \
    --ads interfuser \
    --npc_controller diffscenario_phase2 \
    --disable_smoothness \
    --num_scenarios 100 \
    --duration 180 \
    --output_root /path/to/carla_outputs
```
