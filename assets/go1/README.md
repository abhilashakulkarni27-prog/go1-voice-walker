# Unitree Go1 model

Load `scene_flat.xml`: the Go1 on flat ground, where only the four feet collide.

| Files | Source | License |
|---|---|---|
| `scene_flat.xml`, `go1.xml`, `sensor_feet.xml` | MuJoCo Playground 0.2.0 (`locomotion/go1/xmls`) | Apache 2.0, `LICENSE-mujoco-playground-apache2` |
| `meshes/*.stl`, and the robot description `go1.xml` is based on | MuJoCo Menagerie `unitree_go1`, commit `1b86ece` | BSD 3-Clause, `LICENSE-unitree-bsd3` |

Changes from the originals: files renamed, and mesh/include paths made local to
this folder. The physics is unchanged.
