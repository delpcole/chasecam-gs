# LinkedIn post draft

Fill in the [brackets] with your real numbers once the run is done. Attach `compare.mp4` (real camera | reconstruction) as the video. LinkedIn autoplays it muted, so the side-by-side does the talking. Put the GitHub link in the first comment, not the post, for reach.

---

I rebuilt a real self-driving car's drive from its sensor logs and re-rendered it from a camera that was never there.

[Original author] showed a Tesla-Reality-View-style reconstruction of a Waymo drive on an RTX 3080. I wanted to see if I could reproduce it on an 8 GB RTX 4060, and fix the parts they said were hardest.

The setup:
● 20 s of Phoenix driving from the Waymo Open Dataset (5 cameras + LiDAR)
● 3D Gaussian splatting (gsplat) for the street, supervised with LiDAR depth
● Moving cars swapped for 3D models that follow Waymo's tracked boxes
● NVIDIA Difix to clean up the novel-view renders
● ByteDance's SeedVR2 to remove frame-to-frame flicker

What I did differently:
🚗 Ghost cars: moving cars get masked out of training, and every Gaussian in the volume a car swept through gets deleted. Difix has no smudges left to turn into phantom cars.
🎯 Diffusion strength: one gentle Difix pass on the whole frame, plus a stronger pass only on the car pixels. The inserted cars blend in, and the background doesn't grow new buildings.
🧩 Compositing: I turned the car meshes into Gaussians, so cars and street render in a single pass with correct occlusion.
💥 SeedVR2 crashes: every chunk runs in its own process, so a crash costs one chunk, not the run.

Numbers: [X] h training, [Y] min to render 20 s, on a GPU with less memory than the original.

Close-up cars still look a little off. Learning per-car Gaussians straight from the footage (OmniRe / Street Gaussians) is next.

Code's open source, link in the comments 👇

#ComputerVision #GaussianSplatting #AutonomousVehicles #3D #MachineLearning

---

**First comment:** Code + setup guide: https://github.com/delpcole/chasecam-gs

**Tips**
* Tag the original author; it's their idea and they'll likely engage.
* A 3–4 s GIF of the "stages" video (raw → Difix → SeedVR2) makes a great 2nd image in a carousel or a follow-up post.
* Don't claim real-time; be upfront that it's offline.
