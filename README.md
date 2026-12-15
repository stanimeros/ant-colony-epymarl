# ant-colony-epymarl

A swarm of ants learns to find food, carry it home and leave pheromone trails for each other, with multi-agent
reinforcement learning (MAPPO on [EPyMARL](https://github.com/uoe-agents/epymarl)).

<p align="center">
  <img src="docs/figures/mappo_32x32_demo.gif" width="640" alt="Trained policy on 32×32: ants foraging, pheromone trails and food delivery"/>
</p>

*32 ants on a 32×32 map, trained policy. Red berries are food, yellow is pheromone, the nest is at the bottom.*

## The idea

- Food appears at random on a grid with some walls; the nest is at the bottom centre.
- Each ant only senses what a real ant could: a 3×3 patch around it (walls, food, pheromone), whether it's carrying
  food, and a sense of the way home built from its own steps. No map, no coordinates.
- Ants move in 4 directions or stay. Picking up food, dropping pheromone and delivering to the nest happen automatically.
- The whole colony shares one reward, and wins when all the food is back at the nest.

Full observation, action and reward tables: [`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md).

## Results

| Map | Ants | Food | Peak test success | Run |
|---|--:|--:|--:|---|
| 16×16 | 8 | 12 | ~90% | [rich-armadillo-3](https://wandb.ai/aid26006-university-of-macedonia/ant-colony-foraging/runs/x11wd1h0) |
| 32×32 | 32 | 24 | 87.5% | [playful-cosmos-10](https://wandb.ai/aid26006-university-of-macedonia/ant-colony-foraging/runs/pnle4do2) |

Success means every piece of food was delivered to the nest. Learning curves and run setups are in
[`docs/ENVIRONMENT.md`](docs/ENVIRONMENT.md), and the baselines to beat are in [`docs/REWARDS.md`](docs/REWARDS.md).

## Run it

```bash
./setup.sh   # installs EPyMARL and the patches
./train.sh   # trains in the background; follow with: tail -f logs/train-*.log
```

To stop, kill the `main.py` processes. Don't re-run `./setup.sh` for that: it clears `epymarl/results/`.

## License

MIT for this repository. Files under `epymarl-patches/` modify EPyMARL and stay under its
[Apache 2.0 license](https://github.com/uoe-agents/epymarl/blob/main/LICENSE).
