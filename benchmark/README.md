# Benchmark scenes

| File | Contents |
|---|---|
| `benchmark_500.json` | COCO-format spec: the 500 scenes (800×800) and their 4,459 boxes over 7 classes |
| `benchmark_500_stems.txt` | The 500 file names without extension, sorted. The line index is the generation seed index. |
| `benchmark_500_captions.json` | `{"<file_name>": {"prompt": ...}}`: one caption per scene from Qwen3-VL-32B-Instruct on the real image |
| `image_sha256.txt` | sha256 of each benchmark image, to check your AI-TOD-v2 copy |
| `render_condition_masks.py` | Renders the class-coloured box masks that condition the generator |

Classes (category ids): 0 airplane, 1 bridge, 2 storage-tank, 3 ship, 4 swimming-pool, 5 vehicle, 6 person.
Per-class object counts: 525, 557, 581, 635, 249, 1,266, 646. The scenes come from the AI-TOD-v2 test split
with the xView-sourced images removed ("wo_xview"): 201 from DOTA, 99 from VisDrone, 200 from other sources.

## Get the images

We do not redistribute AI-TOD images. Download AI-TOD-v2 from its official source
(<https://github.com/Chasel-Tsui/mmdet-aitod>, which links the AI-TOD-v2 annotations and the build
tools in <https://github.com/jwwangchn/AI-TOD>). The xView part is not needed. Put the test images in one
directory, named by `file_name` (e.g. `9999977_00000_d_0000053__600_278.png`), then check them:

```bash
B=$PWD/benchmark
cd <AI-TOD image dir> && sha256sum -c $B/image_sha256.txt     # all 500 must print OK
```

If any image differs, Det4 and Appearance will not match the paper. The Appearance reference bank
(`scoring/reference/reference_manifest.json`) also uses other AI-TOD-v2 test images; keep the whole
test split in the same directory.

## Condition masks

```bash
python benchmark/render_condition_masks.py --benchmark benchmark/benchmark_500.json --out masks/
```

Each mask is an 800×800 black canvas with one filled rectangle per box in its class colour, drawn
largest box first so small boxes stay on top. Feed `masks/<file_name>` and the caption to your
generator and save the output as `<file_name>`. A layout-only generator may ignore the captions;
a text-conditioned one should use them, since they are part of the benchmark input.
