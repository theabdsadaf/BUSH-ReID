# Training inputs

Supply a legally accessible local copy of each dataset and obtain the DINOv3 ViT-S/16 weights through the upstream access process. Both E100 runners expect the pretrained state dictionary at `teachers/checkpoint_backup/dinov3/dinov3_vits16.pth` beneath `--inputs`. Its SHA-256 is `08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d`. [DINOv3 source and model access](https://github.com/facebookresearch/dinov3)

## MARS

The runner reads these paths under `--inputs`.

| Path | Purpose |
|---|---|
| `unified_teacher/v2_split.json` | Fixed train and validation tracklet IDs |
| `datasets/mars_tracklet_manifest.json` | Tracklet records, identity, camera and sampled frames |
| `embeddings/psta/train_*.pt` | Frozen PSTA embeddings aligned by tracklet ID |
| `datasets/MARS/info/` | Official test filenames, tracklet rows and query indices |
| `datasets/downloads/mars_kaggle.zip` | Local source for frames absent from `--frames-root` |

The historical name of the split directory refers to data preparation. The E100 runner loads PSTA as its sole teacher. The runner checks the split, manifest, pretrained weights and assembled teacher table. It prepares needed frames under the writable frame root. Use a dedicated copy of the input layout and a separate run directory.

If your authorized raw ZIP is already stored elsewhere, pass its path with `--frames-archive`. The MARS runners can read it in place.

## Duke

Supply the authorized extracted dataset with the `train`, `query` and `gallery` directories. The optional manifest command writes relative frame paths. Keep the resulting file with your private data.

~~~bash
python datasets/prepare_duke.py /data/DukeMTMC-VideoReID /data/private/duke-tracklets.json
~~~

The E100 trainer reads the precomputed PSTA cache from `--teacher-cache`. It verifies the original data digest, teacher weights digest, PSTA revision and normalized embedding-table digest. The table contains 1,024 features per training tracklet. Training holds out 70 identities from 702, leaving 632 training classes.

To reconstruct the 1,976-row cache, use the original authorized Duke PSTA weights, the recorded PSTA checkout and the same CUDA environment. The generator checks the data digest and every output row through the final table checksum.

~~~bash
python datasets/cache_duke_teacher.py --root /data/DukeMTMC-VideoReID --psta /work/PSTA --weights /data/private/PSTA_DUKE.pth --output /data/private/duke_teacher_cache.pt
~~~
