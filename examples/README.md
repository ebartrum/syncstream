# Re-angling examples

The source videos, captions and cameras of the re-angling results on the project page (all but the one-minute
podcast). `bash examples/reangle_examples.sh` re-angles all of them with the student; each call is one
`reangle.py` command, so single examples are easy to run on their own.

| section of the page | clips | camera | frames |
|---|---|---|---|
| Comparisons: Re-Angling | market, runway (az), experiment (el), martial_arts (dis) | fixed | 81 |
| Long Video Re-Angling | bike, quartet | 8 fixed cameras on a 30° cone (`cameras/`) | 209, 129 |
| Moving Camera: Re-Angling | motorcycle, skyline, podcaster, workshop | 120° orbit at 0.75°/frame | 161 |

The cameras, captions and lengths are the page's. The page's videos were sampled by our research code, whose random
streams differ from this release's, so a run gives a new sample from the same model with the same inputs rather than
the page's video pixel for pixel.

All ten clips are static-camera videos held out from training. They are clips of the
[UltraVideo](https://huggingface.co/datasets/APRIL-AIGC/UltraVideo) dataset, redistributed here under its licence
for non-commercial research only (see [LICENSE_UltraVideo.md](LICENSE_UltraVideo.md)); `captions/` are our own.

| clip | UltraVideo clip | original video |
|---|---|---|
| market | 76386e59-0aaa-4fe5-b763-1389546cd4fa | youtube.com/watch?v=t2TGvr7DA6g |
| runway | 1fa10a02-a2ed-4b05-9acc-5b2f508a1095 | youtube.com/watch?v=rHBCxpafP6o |
| experiment | 211655fa-69ef-4bd2-abf7-d7cbe413b0d2 | youtube.com/watch?v=bVx-PFkDf_E |
| martial_arts | 5b2d6782-f5e2-4d72-be6a-e0743bb27341 | youtube.com/watch?v=oRGUp1F4lzI |
| bike | 7d2afc3b-d3ca-4fd6-a316-3ba6ab59750a | youtube.com/watch?v=h9psV_IQN_c |
| quartet | 950d6b56-de79-458e-b986-e57b652e0c71 | youtube.com/watch?v=Cz1e6jLYVVE |
| motorcycle | 5f2beb1a-33bc-489f-bcb1-4d6c40432b01 | youtube.com/watch?v=mwCecSIxOiE |
| skyline | 61abc583-dfeb-451c-805a-45d8a12d44a2 | youtube.com/watch?v=J62Gn01e5a0 |
| podcaster | fb427121-dbf4-4777-ae92-dca042c558e5 | youtube.com/watch?v=CDx2fxb5ZF4 |
| workshop | 6299d4db-f0c8-4380-94df-433352ccea97 | youtube.com/watch?v=enZAMdsMwYo |
