# Examples

The inputs of results on our project page, so that they can be generated again.

## Text to two-view video

`bash examples/t2mv_examples.sh` generates them all from the prompts in `prompts/`:

| section of the page | prompts | camera | frames |
|---|---|---|---|
| Comparisons: Two-View Generation | couple, florist (az), curly_hair (el), tropical (dis) | fixed | 81 |
| Moving Camera: Two-View Generation | clownfish, fountain | 120° orbit at 0.75°/frame | 161 |
| Long Two-View Generation | greek (4 m dolly, `cameras/dolly_4m.json`), workbench (az), candles (el) | fixed | 481 |

couple, curly_hair, tropical and candles are prompts of MV-Forcing's evaluation set; the others were written for our
page.

## Re-angling

The source videos, captions and cameras of five re-angling results on the project page.
`bash examples/reangle_examples.sh` re-angles all of them with the student; each call is one `reangle.py` command,
so single examples are easy to run on their own.

| section of the page | clips | camera | frames |
|---|---|---|---|
| Long Video Re-Angling | bike, quartet | 8 fixed cameras on a 30° cone (`cameras/`) | 209, 129 |
| Moving Camera: Re-Angling | motorcycle, podcaster, workshop | 120° orbit at 0.75°/frame | 161 |

The cameras, captions and lengths are the page's. For both tasks, the page's videos were sampled by our research code,
whose random streams differ from this release's, so a run gives a new sample from the same model with the same inputs
rather than the page's video pixel for pixel.

All five clips are static-camera videos held out from training. They are clips of the
[UltraVideo](https://huggingface.co/datasets/APRIL-AIGC/UltraVideo) dataset, redistributed here under its licence
for non-commercial research only (see [LICENSE_UltraVideo.md](LICENSE_UltraVideo.md)); `captions/` are our own.

| clip | UltraVideo clip | original video |
|---|---|---|
| bike | 7d2afc3b-d3ca-4fd6-a316-3ba6ab59750a | youtube.com/watch?v=h9psV_IQN_c |
| quartet | 950d6b56-de79-458e-b986-e57b652e0c71 | youtube.com/watch?v=Cz1e6jLYVVE |
| motorcycle | 5f2beb1a-33bc-489f-bcb1-4d6c40432b01 | youtube.com/watch?v=mwCecSIxOiE |
| podcaster | fb427121-dbf4-4777-ae92-dca042c558e5 | youtube.com/watch?v=CDx2fxb5ZF4 |
| workshop | 6299d4db-f0c8-4380-94df-433352ccea97 | youtube.com/watch?v=enZAMdsMwYo |
