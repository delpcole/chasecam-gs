Put your vehicle models here (they're git-ignored; check each model's license before committing one).

* `ego.glb`: the hero car. In the original post this was made with GPT-Image (reference image) + Tripo (image to 3D).
* Any other `.glb` files for traffic. List them in `render.actors.models` in your config.

Check the orientation before a long render:

    python -m chasecam.preview_vehicle assets/ego.glb --mesh_up +y --mesh_forward +z --out ego_preview.png

The nose must point right in both views. If it doesn't, change `--mesh_forward` (e.g. `-z`, `+x`)
and put the same value in `render.ego.mesh_forward`.
